//! CPU sampling and stream-ordered CUDA and HIP launches. Torch owns all tensor storage.
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::slice;
use std::sync::{Mutex, OnceLock};

type Handle = *mut c_void;
#[link(name = "dl")]
extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> Handle;
    fn dlsym(lib: Handle, name: *const c_char) -> Handle;
    fn dlerror() -> *const c_char;
}

unsafe fn library(path: &CStr) -> Result<Handle, String> {
    let lib = dlopen(path.as_ptr(), 2);
    if lib.is_null() {
        Err(CStr::from_ptr(dlerror()).to_string_lossy().into_owned())
    } else {
        Ok(lib)
    }
}
macro_rules! symbol {
    ($lib:expr, $hip:expr, $cu_name:literal, $hip_name:literal, $typ:ty) => {{
        let name = if $hip {
            concat!($hip_name, "\0")
        } else {
            concat!($cu_name, "\0")
        };
        let p = dlsym($lib, name.as_ptr().cast());
        if p.is_null() {
            return Err(format!("missing {}", name.trim_end_matches('\0')));
        }
        std::mem::transmute::<Handle, $typ>(p)
    }};
}

type GetContext = unsafe extern "C" fn(*mut Handle) -> c_int;
type LoadModule = unsafe extern "C" fn(*mut Handle, *const u8, c_uint, Handle, Handle) -> c_int;
type GetFunction = unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> c_int;
type Launch = unsafe extern "C" fn(
    Handle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    Handle,
    *mut Handle,
    *mut Handle,
) -> c_int;
struct DeviceModule {
    handle: usize,
    functions: HashMap<String, usize>,
}

struct Driver {
    code: Vec<u8>,
    context: GetContext,
    context_device: unsafe extern "C" fn(*mut i32) -> i32,
    primary: unsafe extern "C" fn(*mut Handle, i32) -> i32,
    set_context: unsafe extern "C" fn(Handle) -> i32,
    primary_contexts: Mutex<HashMap<i32, usize>>,
    load_module: LoadModule,
    get_function: GetFunction,
    launch: Launch,
    // Device modules and functions belong to the device context that loaded them.
    modules: Mutex<HashMap<usize, DeviceModule>>,
}
fn check(call: &str, result: i32) -> Result<(), String> {
    if result == 0 {
        Ok(())
    } else {
        Err(format!("{call} returned {result}"))
    }
}

unsafe fn initialize(hip: bool, rtc: &CStr) -> Result<Driver, String> {
    type Create =
        unsafe extern "C" fn(*mut Handle, *const c_char, *const c_char, i32, Handle, Handle) -> i32;
    type Compile = unsafe extern "C" fn(Handle, i32, *const *const c_char) -> i32;
    type Size = unsafe extern "C" fn(Handle, *mut usize) -> i32;
    type Read = unsafe extern "C" fn(Handle, *mut u8) -> i32;
    type Destroy = unsafe extern "C" fn(*mut Handle) -> i32;
    let compiler = library(rtc)?;
    let driver = library(if hip {
        c"libamdhip64.so.7"
    } else {
        c"libcuda.so.1"
    })?;
    let create = symbol!(
        compiler,
        hip,
        "nvrtcCreateProgram",
        "hiprtcCreateProgram",
        Create
    );
    let compile = symbol!(
        compiler,
        hip,
        "nvrtcCompileProgram",
        "hiprtcCompileProgram",
        Compile
    );
    let log_size = symbol!(
        compiler,
        hip,
        "nvrtcGetProgramLogSize",
        "hiprtcGetProgramLogSize",
        Size
    );
    let log = symbol!(
        compiler,
        hip,
        "nvrtcGetProgramLog",
        "hiprtcGetProgramLog",
        Read
    );
    let size = symbol!(compiler, hip, "nvrtcGetPTXSize", "hiprtcGetCodeSize", Size);
    let read = symbol!(compiler, hip, "nvrtcGetPTX", "hiprtcGetCode", Read);
    let destroy = symbol!(
        compiler,
        hip,
        "nvrtcDestroyProgram",
        "hiprtcDestroyProgram",
        Destroy
    );
    let source = CString::new(include_str!("kernels.cu")).unwrap();
    let mut program = ptr::null_mut();
    check(
        "CreateProgram",
        create(
            &mut program,
            source.as_ptr(),
            c"principia.cu".as_ptr(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        ),
    )?;
    let options = if hip {
        [
            c"--offload-arch=gfx1201".as_ptr(),
            c"-DPRINCIPIA_HIP".as_ptr(),
        ]
    } else {
        [
            c"--gpu-architecture=compute_80".as_ptr(),
            c"--std=c++17".as_ptr(),
        ]
    };
    let code = (|| {
        if compile(program, options.len() as i32, options.as_ptr()) != 0 {
            let mut n = 0;
            check("GetProgramLogSize", log_size(program, &mut n))?;
            let mut bytes = vec![0; n];
            check("GetProgramLog", log(program, bytes.as_mut_ptr()))?;
            return Err(String::from_utf8_lossy(&bytes).into_owned());
        }
        let mut len = 0;
        check("GetCodeSize", size(program, &mut len))?;
        let mut code = vec![0; len];
        check("GetCode", read(program, code.as_mut_ptr()))?;
        Ok(code)
    })();
    destroy(&mut program);
    Ok(Driver {
        code: code?,
        primary: symbol!(
            driver,
            hip,
            "cuDevicePrimaryCtxRetain",
            "hipDevicePrimaryCtxRetain",
            unsafe extern "C" fn(*mut Handle, i32) -> i32
        ),
        set_context: symbol!(
            driver,
            hip,
            "cuCtxSetCurrent",
            "hipCtxSetCurrent",
            unsafe extern "C" fn(Handle) -> i32
        ),
        primary_contexts: Mutex::default(),
        context: symbol!(
            driver,
            hip,
            "cuCtxGetCurrent",
            "hipCtxGetCurrent",
            GetContext
        ),
        context_device: symbol!(
            driver,
            hip,
            "cuCtxGetDevice",
            "hipCtxGetDevice",
            unsafe extern "C" fn(*mut i32) -> i32
        ),
        load_module: symbol!(
            driver,
            hip,
            "cuModuleLoadDataEx",
            "hipModuleLoadDataEx",
            LoadModule
        ),
        get_function: symbol!(
            driver,
            hip,
            "cuModuleGetFunction",
            "hipModuleGetFunction",
            GetFunction
        ),
        launch: symbol!(
            driver,
            hip,
            "cuLaunchKernel",
            "hipModuleLaunchKernel",
            Launch
        ),
        modules: Mutex::default(),
    })
}
static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();
thread_local! {static ERROR: RefCell<CString> = RefCell::new(CString::default());}
#[no_mangle]
pub extern "C" fn kernel_error() -> *const c_char {
    ERROR.with(|s| s.borrow().as_ptr())
}

/// # Safety
/// Both strings must be NUL-terminated. The argument slots must match the named kernel's
/// signature and refer to storage that stays valid until the stream completes.
#[no_mangle]
pub unsafe extern "C" fn launch_model_kernel(
    hip: bool,
    rtc: *const c_char,
    name: *const c_char,
    grid_x: u32,
    grid_y: u32,
    threads: u32,
    device: i32,
    stream: u64,
    args: *mut u64,
    nargs: usize,
) -> i32 {
    let result: Result<(), String> = (|| {
        let api = DRIVER
            .get_or_init(|| initialize(hip, CStr::from_ptr(rtc)))
            .as_ref()
            .map_err(Clone::clone)?;
        let mut ctx = ptr::null_mut();
        check("CtxGetCurrent", (api.context)(&mut ctx))?;
        // Autograd worker threads may have a stream selected but no current driver context.
        if ctx.is_null() {
            let mut primary = api.primary_contexts.lock().unwrap();
            if let Some(&cached) = primary.get(&device) {
                ctx = cached as Handle;
            } else {
                check("DevicePrimaryCtxRetain", (api.primary)(&mut ctx, device))?;
                primary.insert(device, ctx as usize);
            }
            check("CtxSetCurrent", (api.set_context)(ctx))?;
        }
        let mut active = -1;
        check("CtxGetDevice", (api.context_device)(&mut active))?;
        if active != device {
            return Err(format!(
                "GPU context is on device {active}, expected {device}"
            ));
        }
        let kernel_name = CStr::from_ptr(name).to_str().map_err(|e| e.to_string())?;
        let function = {
            let mut cache = api.modules.lock().unwrap();
            let module = match cache.entry(ctx as usize) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let mut module = ptr::null_mut();
                    check(
                        "ModuleLoadDataEx",
                        (api.load_module)(
                            &mut module,
                            api.code.as_ptr(),
                            0,
                            ptr::null_mut(),
                            ptr::null_mut(),
                        ),
                    )?;
                    e.insert(DeviceModule {
                        handle: module as usize,
                        functions: HashMap::new(),
                    })
                }
            };
            if let Some(&f) = module.functions.get(kernel_name) {
                f
            } else {
                let mut f = ptr::null_mut();
                check(
                    "ModuleGetFunction",
                    (api.get_function)(&mut f, module.handle as Handle, name),
                )?;
                module.functions.insert(kernel_name.to_owned(), f as usize);
                f as usize
            }
        };
        let mut params: Vec<Handle> = slice::from_raw_parts_mut(args, nargs)
            .iter_mut()
            .map(|v| (v as *mut u64).cast())
            .collect();
        check(
            kernel_name,
            (api.launch)(
                function as Handle,
                grid_x,
                grid_y,
                1,
                threads,
                1,
                1,
                0,
                stream as Handle,
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
        )
    })();
    match result {
        Ok(()) => 0,
        Err(message) => {
            ERROR.with(|e| {
                *e.borrow_mut() = CString::new(message.trim_end_matches('\0')).unwrap_or_default()
            });
            -1
        }
    }
}

/// Edges are triples (a,b,row). Sort neutral edges by canonical pair, preserving
/// duplicate order so the last observation wins.
///
/// # Safety
/// Each input must contain its stated number of triples. Output must hold `limit` quads.
#[no_mangle]
pub unsafe extern "C" fn extract_quads_i64(
    pos: *const [i64; 3],
    npos: usize,
    neg: *const [i64; 3],
    nneg: usize,
    first_only: bool,
    out: *mut [i64; 4],
    limit: usize,
) -> usize {
    if limit == 0 {
        return 0;
    }
    let positive = slice::from_raw_parts(pos, npos);
    let negative = slice::from_raw_parts(neg, nneg);
    let mut count = 0;
    let find = |a: i64, b: i64| {
        let key = (a.min(b), a.max(b));
        let end = negative.partition_point(|e| (e[0], e[1]) <= key);
        end.checked_sub(1)
            .map(|idx| negative[idx])
            .filter(|e| (e[0], e[1]) == key)
            .map(|e| e[2])
    };
    for (i, &[a, b, left]) in positive.iter().enumerate() {
        for &[c, d, right] in &positive[i + 1..] {
            if a == c || a == d || b == c || b == d {
                continue;
            }
            for (p, q) in [((a, d), (c, b)), ((a, c), (b, d))] {
                if let (Some(x), Some(y)) = (find(p.0, p.1), find(q.0, q.1)) {
                    out.add(count).write([left, right, x, y]);
                    count += 1;
                    if count == limit {
                        return count;
                    }
                    if first_only {
                        break;
                    }
                }
            }
        }
    }
    count
}

/// # Safety
/// Each input must contain `n` aligned elements. Output must hold at least
/// `min(n, tiles * per_tile)` indices, disjoint from the input arrays.
#[no_mangle]
pub unsafe extern "C" fn pack_somatic_pairs(
    tile: *const i64,
    target: *const f64,
    weight: *const f64,
    order: *const i64,
    n: usize,
    tiles: usize,
    per_tile: usize,
    out: *mut i64,
) -> usize {
    let mut used = vec![0; tiles];
    let mut count = 0;
    for &idx in slice::from_raw_parts(order, n) {
        let i = idx as usize;
        if i >= n {
            continue;
        }
        let t = *tile.add(i) as usize;
        let w = *weight.add(i);
        if t < tiles
            && used[t] < per_tile
            && w.is_finite()
            && w > 0.
            && (*target.add(i)).is_finite()
        {
            used[t] += 1;
            out.add(count).write(idx);
            count += 1;
        }
    }
    count
}
