// The driver API receives pointers and integer scalars in 64-bit argument slots.
using I = long long;
using BF = unsigned short;
__device__ float bfval(BF x) { return __uint_as_float(((unsigned)x) << 16); }
__device__ BF bfpack(float x) {
#ifdef PRINCIPIA_HIP
    // Round to nearest even and retain NaN payloads that would round to infinity.
    unsigned u=__float_as_uint(x);
    if ((u&0x7fffffffU)>0x7f800000U) return (u>>16)|0x40U;
    return (u+0x7fffU+((u>>16)&1U))>>16;
#else
    BF b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(x));
    return b;
#endif
}
__device__ float cast(float x, I bf) { return bf ? bfval(bfpack(x)) : x; }
__device__ float read(const void* p, I i, I bf) {
    return bf ? bfval(((const BF*)p)[i]) : ((const float*)p)[i];
}
__device__ void write(void* p, I i, float x, I bf) {
    if (bf) ((BF*)p)[i] = bfpack(x); else ((float*)p)[i] = x;
}
__device__ float warp_sum(float x) {
#ifdef PRINCIPIA_HIP
    for(int offset=16; offset; offset>>=1) x += __shfl_down(x,offset,32);
#else
    for(int offset=16; offset; offset>>=1) x += __shfl_down_sync(0xffffffff,x,offset);
#endif
    return x;
}
// Called collectively by a full block, including lanes beyond the feature width.
__device__ float block_sum(float x) {
    __shared__ float partial[32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    x=warp_sum(x);
    if(!lane) partial[warp]=x;
    __syncthreads();
    if(!warp) {
        x=warp_sum(lane<blockDim.x/32 ? partial[lane] : 0.f);
        if(!lane) partial[0]=x;
    }
    __syncthreads();
    x=partial[0];
    __syncthreads();
    return x;
}
constexpr float EPS=1.1920928955078125e-7f;

extern "C" __global__ void swiglu(const void* p,void* out,I width,I bf) {
    int d=blockIdx.y*blockDim.x+threadIdx.x;
    if(d>=width) return;
    I i=(I)blockIdx.x*width+d, j=i+(I)blockIdx.x*width;
    float g=read(p,j,bf), v=read(p,j+width,bf);
    write(out,i,cast(g/(1.f+expf(-g)),bf)*v,bf);
}
extern "C" __global__ void swiglu_grad(const void* p,const void* dy,void* dp,I width,I bf) {
    int d=blockIdx.y*blockDim.x+threadIdx.x;
    if(d>=width) return;
    I i=(I)blockIdx.x*width+d, j=i+(I)blockIdx.x*width;
    float g=read(p,j,bf), v=read(p,j+width,bf), t=read(dy,i,bf), sig=1.f/(1.f+expf(-g));
    write(dp,j,cast(t*v,bf)*sig*(1.f+g*(1.f-sig)),bf);
    write(dp,j+width,t*cast(g*sig,bf),bf);
}
extern "C" __global__ void film(const void* z,const float* w,const void* film,void* out,float* rstd,I S,I D,I bf) {
    int row=blockIdx.x, n=row/S;
    float sq=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        float x=read(z,row*D+d,bf); sq+=x*x;
    }
    float r=rsqrtf(block_sum(sq)/D+EPS);
    if(threadIdx.x==0) rstd[row]=r;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d, j=n*2*D+d;
        float norm=cast(read(z,i,bf)*r*w[d],bf);
        float scale=cast(1.f+cast(tanhf(read(film,j,bf)),bf),bf);
        write(out,i,cast(norm*scale,bf)+read(film,j+D,bf),bf);
    }
}
extern "C" __global__ void film_grad(const void* z,const float* w,const void* film,const void* dy,
    const float* rstd,void* dz,I S,I D,I bf) {
    int row=blockIdx.x, n=row/S;
    float r=rstd[row], dot=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        float scale=cast(1.f+cast(tanhf(read(film,n*2*D+d,bf)),bf),bf);
        dot+=cast(read(dy,i,bf)*scale,bf)*w[d]*(read(z,i,bf)*r);
    }
    dot=block_sum(dot)/D;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        float scale=cast(1.f+cast(tanhf(read(film,n*2*D+d,bf)),bf),bf);
        write(dz,i,r*(cast(read(dy,i,bf)*scale,bf)*w[d]-read(z,i,bf)*r*dot),bf);
    }
}
extern "C" __global__ void film_params(const void* z,const float* w,const void* film,const void* dy,
    const float* rstd,void* df,float* dw,I S,I D,I bf) {
    I n=blockIdx.x, d=(I)blockIdx.y*blockDim.x+threadIdx.x;
    if(d>=D) return;
    I j=n*2*D+d;
    float t=cast(tanhf(read(film,j,bf)),bf), scale=cast(1.f+t,bf);
    float ds=0, db=0, weight=0;
    for(int s=0;s<S;s++) {
        I row=n*S+s,i=row*D+d;
        float g=read(dy,i,bf), x=read(z,i,bf)*rstd[row];
        ds+=cast(g*cast(x*w[d],bf),bf); db+=g; weight+=cast(g*scale,bf)*x;
    }
    write(df,j,cast(ds,bf)*cast(1.f-cast(t*t,bf),bf),bf);
    write(df,j+D,db,bf);
    dw[n*D+d]=weight;
}

// Keep the learned dense memory map on Tensor Cores between these two fusions.
// Read the fixed-span ring directly. At startup all three pointers may alias the initial state.
extern "C" __global__ void lag(const void* h0,const void* h1,const void* h2,const void* z,
    const void* alpha,void* past,I count,I bf) {
    I i=(I)blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    const void* history[3]={h0,h1,h2};
    float v=0, cur=read(z,i,bf);
    #pragma unroll
    for(int k=0;k<3;k++)
        v+=cast(read(alpha,k,bf)*cast(read(history[k],i,bf)-cur,bf),bf);
    write(past,i,v,bf);
}
extern "C" __global__ void lag_grad(const void* h0,const void* h1,const void* h2,const void* z,
    const void* a,const void* dy,void* dh0,void* dh1,void* dh2,void* dz,float* da,I count,I bf) {
    I i=(I)blockIdx.x*blockDim.x+threadIdx.x;
    const void* history[3]={h0,h1,h2};
    void* gradients[3]={dh0,dh1,dh2};
    float g=i<count?read(dy,i,bf):0, cur=i<count?read(z,i,bf):0, sum=0;
    #pragma unroll
    for(int k=0;k<3;k++) {
        float product=0;
        if(i<count) {
            float grad=cast(g*read(a,k,bf),bf);
            write(gradients[k],i,grad,bf); sum+=grad;
            product=cast(g*cast(read(history[k],i,bf)-cur,bf),bf);
        }
        float total=block_sum(product);
        if(!threadIdx.x) da[k*gridDim.x+blockIdx.x]=total;
    }
    if(i<count) write(dz,i,-sum,bf);
}
__device__ float mz_value(float h,float z0,float mem,float beta,I bf) {
    float homeo=cast(h+cast(beta*cast(z0-h,bf),bf),bf);
    return cast(homeo+cast(.25f*mem,bf),bf);
}
extern "C" __global__ void mz(const void* h,const void* z0,const void* mem,const void* beta,
    const float* w,void* out,float* rstd,I D,I bf) {
    int row=blockIdx.x;
    float b=read(beta,0,bf),sq=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        float v=mz_value(read(h,i,bf),read(z0,i,bf),read(mem,i,bf),b,bf); sq+=v*v;
    }
    float r=rsqrtf(block_sum(sq)/D+EPS);
    if(!threadIdx.x) rstd[row]=r;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        float v=mz_value(read(h,i,bf),read(z0,i,bf),read(mem,i,bf),b,bf);
        write(out,i,r*v*w[d],bf);
    }
}
extern "C" __global__ void mz_grad(const void* h,const void* z0,const void* mem,const void* beta,
    const float* w,const float* rstd,const void* dy,void* dh,void* dz0,void* dm,float* db,I D,I bf) {
    I row=blockIdx.x;
    float b=read(beta,0,bf),r=rstd[row],dot=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        float v=mz_value(read(h,i,bf),read(z0,i,bf),read(mem,i,bf),b,bf);
        dot+=read(dy,i,bf)*w[d]*(r*v);
    }
    dot=block_sum(dot)/D;
    float dbeta=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        float state=read(h,i,bf),base=read(z0,i,bf);
        float x=mz_value(state,base,read(mem,i,bf),b,bf)*r, g=read(dy,i,bf);
        float dv=cast(r*(g*w[d]-x*dot),bf), dbase=cast(dv*b,bf);
        write(dh,i,dv-dbase,bf); write(dz0,i,dbase,bf); write(dm,i,.25f*dv,bf);
        dbeta+=cast(dv*cast(base-state,bf),bf);
    }
    float total=block_sum(dbeta);
    if(!threadIdx.x) db[row]=total;
}
extern "C" __global__ void mz_weight(const void* h,const void* z0,const void* mem,const void* beta,
    const float* rstd,const void* dy,float* partial,I rows,I D,I bf) {
    I d=(I)blockIdx.y*blockDim.x+threadIdx.x, first=(I)blockIdx.x*32;
    if(d>=D) return;
    float b=read(beta,0,bf), v=0;
    for(I row=first;row<first+32 && row<rows;row++) {
        I i=row*D+d;
        float x=mz_value(read(h,i,bf),read(z0,i,bf),read(mem,i,bf),b,bf)*rstd[row];
        v+=read(dy,i,bf)*x;
    }
    partial[(I)blockIdx.x*D+d]=v;
}

#ifndef PRINCIPIA_HIP
// The ragged modality projection uses Ampere matrix instructions.
__device__ float halfval(BF x) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
    return y;
}
__device__ unsigned pack_bf16(float lo, float hi) {
    return (unsigned)bfpack(lo) | ((unsigned)bfpack(hi) << 16);
}

__device__ unsigned input_pair(const BF* x, const bool* mask, I k, I width) {
    float lo = k < width && (!mask || !mask[k]) ? halfval(x[k]) : 0.f;
    float hi = k+1 < width && (!mask || !mask[k+1]) ? halfval(x[k+1]) : 0.f;
    return pack_bf16(lo, hi);
}

// Compact each modality in gene order. Keeping the mapping fixed across forward and
// backward lets both matrix contractions skip unmeasured genes without a host read.
extern "C" __global__ void project_index(const I* genes,const bool* keep,const int* rows,const I* meta,
    bool* present,int2* index,int* lengths,I N,I G,I M) {
    int m=blockIdx.x, t=threadIdx.x, warp=t/32, lane=t%32;
    __shared__ int offset[8],total;
    if(!t) total=0;
    __syncthreads();
    for(int base=0;base<N;base+=256) {
        int n=base+t;
        I gene=n<N ? genes[n] : -1;
        int row=keep[m] && gene>=0 && gene<G ? rows[m*G+gene] : -1;
        bool valid=row>=0 && row<meta[4*m+1];
        if(n<N) present[n*M+m]=valid;
        unsigned active=__ballot_sync(0xffffffffU,valid);
        if(!lane) offset[warp]=__popc(active);
        __syncthreads();
        if(!t) {
            int end=total;
            for(int w=0;w<8;w++) {
                int count=offset[w];
                offset[w]=end;
                end+=count;
            }
            total=end;
        }
        __syncthreads();
        if(valid) {
            int dst=offset[warp]+__popc(active&((1U<<lane)-1U));
            index[m*N+dst]=make_int2(n,row);
        }
        __syncthreads();
    }
    if(!t) lengths[m]=total;
}

__device__ void mma16(float* c,unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// A warp projects sixteen distinct measured rows onto eight output channels.
// Each lane owns two channels apiece in rows group and group+8 of an MMA tile.
extern "C" __global__ void project_bf16(const int2* index,const int* lengths,const BF* values,
    const I* meta,const bool* mask,const float* weights,const float* params,float* out,
    float* xhat,float* rstd,I N,I M,I B) {
    int m=blockIdx.y,first=16*blockIdx.x,rem=lengths[m]-first;
    if(rem<=0) return;
    int lane=threadIdx.x%32, warp=threadIdx.x/32, group=lane/4, pair=2*(lane%4);
    I width=meta[4*m+2],col=meta[4*m+3];
    index+=m*N+first;
    params+=m*3*B;
    values+=meta[4*m];
    if(mask) mask+=col;
    int2 lo=group<rem ? index[group] : make_int2(-1,0);
    int2 hi=group+8<rem ? index[group+8] : make_int2(-1,0);
    const BF *x0=values+lo.y*width, *x1=values+hi.y*width;
    float sq[2]={0,0};
    for(int base=8*warp;base<B;base+=64) {
        float c[4]={0,0,0,0};
        for(I k0=0;k0<width;k0+=16) {
            I k=k0+pair;
            unsigned a0=lo.x>=0 ? input_pair(x0,mask,k,width) : 0;
            unsigned a1=hi.x>=0 ? input_pair(x1,mask,k,width) : 0;
            unsigned a2=lo.x>=0 ? input_pair(x0,mask,k+8,width) : 0;
            unsigned a3=hi.x>=0 ? input_pair(x1,mask,k+8,width) : 0;
            unsigned b0=0,b1=0;
            if(base+group<B) {
                const float* w=weights+col*B+(base+group)*width;
                b0=pack_bf16(k<width?w[k]:0.f,k+1<width?w[k+1]:0.f);
                b1=pack_bf16(k+8<width?w[k+8]:0.f,k+9<width?w[k+9]:0.f);
            }
            mma16(c,a0,a1,a2,a3,b0,b1);
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
            int d=base+pair+(j&1),n=j<2?lo.x:hi.x;
            if(n>=0 && d<B) {
                float y=cast(c[j]+cast(params[d],1),1);
                out[(n*M+m)*B+d]=y;
                sq[j/2]+=y*y;
            }
        }
    }
    __shared__ float partial[8][16],scale[16];
    #pragma unroll
    for(int j=0;j<2;j++) {
        float v=sq[j];
        v+=__shfl_down_sync(0xffffffffU,v,2,4);
        v+=__shfl_down_sync(0xffffffffU,v,1,4);
        if(!pair) partial[warp][group+8*j]=v;
    }
    __syncthreads();
    int t=threadIdx.x;
    if(t<16 && t<rem) {
        float sum=0;
        for(int w=0;w<8;w++) sum+=partial[w][t];
        scale[t]=rsqrtf(sum/B+EPS);
        if(rstd) rstd[index[t].x*M+m]=scale[t];
    }
    __syncthreads();
    for(int row=warp;row<16 && row<rem;row+=8) {
        I offset=(index[row].x*M+m)*B;
        for(int d=lane;d<B;d+=32) {
            float x=out[offset+d]*scale[row];
            if(xhat) xhat[offset+d]=x;
            out[offset+d]=x*params[B+d]+params[2*B+d];
        }
    }
}

extern "C" __global__ void project_fp32(const int2* index,const int* lengths,const BF* values,
    const I* meta,const bool* mask,const float* weights,const float* params,float* out,
    float* xhat,float* rstd,I N,I M,I B) {
    int m=blockIdx.y;
    if(blockIdx.x>=lengths[m]) return;
    int2 row=index[m*N+blockIdx.x];
    I pair=row.x*M+m,K=meta[4*m+2],col=meta[4*m+3],off=meta[4*m]+row.y*K;
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float sq=0;
    for(int d=warp;d<B;d+=blockDim.x/32) {
        float acc=0;
        for(int k=lane;k<K;k+=32) {
            float x=(!mask || !mask[col+k]) ? halfval(values[off+k]) : 0.f;
            acc=fmaf(x,weights[col*B+d*K+k],acc);
        }
        acc=warp_sum(acc);
        if(!lane) {
            float y=acc+params[m*3*B+d];
            out[pair*B+d]=y;
            sq+=y*y;
        }
    }
    float r=rsqrtf(block_sum(sq)/B+EPS);
    if(!threadIdx.x && rstd) rstd[pair]=r;
    for(int d=threadIdx.x;d<B;d+=blockDim.x) {
        I i=pair*B+d;
        float v=out[i]*r;
        if(xhat) xhat[i]=v;
        out[i]=v*params[(m*3+1)*B+d]+params[(m*3+2)*B+d];
    }
}
extern "C" __global__ void project_grad(const int2* index,const int* lengths,const float* xhat,
    const float* rstd,const float* params,const float* dy,float* dl,I N,I M,I B,I bf) {
    int m=blockIdx.y;
    if(blockIdx.x>=lengths[m]) return;
    I pair=index[m*N+blockIdx.x].x*M+m;
    float dot=0;
    for(int d=threadIdx.x;d<B;d+=blockDim.x) {
        I i=pair*B+d;
        dot+=dy[i]*params[(m*3+1)*B+d]*xhat[i];
    }
    dot=block_sum(dot)/B;
    for(int d=threadIdx.x;d<B;d+=blockDim.x) {
        I i=pair*B+d;
        dl[i]=cast(rstd[pair]*(dy[i]*params[(m*3+1)*B+d]-dot*xhat[i]),bf);
    }
}
extern "C" __global__ void project_params(const int2* index,const int* lengths,const float* xhat,
    const float* dy,const float* dl,float* grad,I N,I M,I B,I bf) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int m=blockIdx.y, d=blockIdx.x*32+lane;
    float db=0,dw=0,de=0;
    if(d<B) for(int n=warp;n<lengths[m];n+=8) {
        I i=(index[m*N+n].x*M+m)*B+d;
        db+=dl[i]; dw+=dy[i]*xhat[i]; de+=dy[i];
    }
    __shared__ float sums[3][8][32];
    sums[0][warp][lane]=db;
    sums[1][warp][lane]=dw;
    sums[2][warp][lane]=de;
    __syncthreads();
    if(!warp && d<B) {
        for(int w=1;w<8;w++) {
            db+=sums[0][w][lane]; dw+=sums[1][w][lane]; de+=sums[2][w][lane];
        }
        grad[(m*3)*B+d]=cast(db,bf);
        grad[(m*3+1)*B+d]=dw;
        grad[(m*3+2)*B+d]=de;
    }
}

extern "C" __global__ void project_weight(const int* tiles,const int2* index,const int* lengths,
    const BF* values,const I* meta,const bool* mask,const float* dl,float* dw,I N,I M,I B,I bf) {
    int m=tiles[3*blockIdx.x],d0=tiles[3*blockIdx.x+1],k0=tiles[3*blockIdx.x+2];
    I width=meta[4*m+2],col=meta[4*m+3];
    int rows=lengths[m];
    index+=m*N;
    if(rows) values+=meta[4*m];
    if(mask) mask+=col;
    if(!bf) {
        int d=d0+threadIdx.x/32,k=k0+threadIdx.x%32;
        if(d>=B || k>=width) return;
        float v=0;
        if(!mask || !mask[k]) for(int t=0;t<rows;t++) {
            int2 r=index[t];
            v=fmaf(dl[(r.x*M+m)*B+d],halfval(values[r.y*width+k]),v);
        }
        dw[col*B+d*width+k]=v;
        return;
    }
    // Two warps form one 32-feature by 8-channel tile of X^T dL.
    int lane=threadIdx.x%32,group=lane/4,pair=2*(lane%4);
    int k=k0+16*(threadIdx.x/32)+group,d=d0+group;
    float c[4]={0,0,0,0};
    for(int t=0;t<rows;t+=16) {
        float a[4]={0,0,0,0},b[4]={0,0,0,0},g[4]={0,0,0,0};
        #pragma unroll
        for(int j=0;j<4;j++) {
            int pos=t+pair+(j/2)*8+(j&1);
            if(pos<rows) {
                int2 r=index[pos];
                if(k<width && (!mask || !mask[k])) a[j]=halfval(values[r.y*width+k]);
                if(k+8<width && (!mask || !mask[k+8])) b[j]=halfval(values[r.y*width+k+8]);
                if(d<B) g[j]=dl[(r.x*M+m)*B+d];
            }
        }
        mma16(c,pack_bf16(a[0],a[1]),pack_bf16(b[0],b[1]),
              pack_bf16(a[2],a[3]),pack_bf16(b[2],b[3]),pack_bf16(g[0],g[1]),pack_bf16(g[2],g[3]));
    }
    #pragma unroll
    for(int j=0;j<4;j++) {
        int out_d=d0+pair+(j&1),out_k=k+8*(j/2);
        if(out_d<B && out_k<width) dw[col*B+out_d*width+out_k]=cast(c[j],1);
    }
}

#endif

// The feed-forward matrix consumes BF16 slots directly. Keep the RMS reduction in FP32.

extern "C" __global__ void rms(const void* z,const float* w,void* out,float* rstd,I D,I bf) {
    I row=blockIdx.x;
    float sq=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        float x=read(z,row*D+d,bf); sq+=x*x;
    }
    float r=rsqrtf(block_sum(sq)/D+EPS);
    if(!threadIdx.x) rstd[row]=r;
    for(int d=threadIdx.x;d<D;d+=blockDim.x)
        write(out,row*D+d,read(z,row*D+d,bf)*r*w[d],bf);
}
extern "C" __global__ void rms_grad(const void* z,const float* w,const void* dy,
    const float* rstd,void* dz,I D,I bf) {
    I row=blockIdx.x;
    float r=rstd[row], dot=0;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        dot+=read(dy,i,bf)*w[d]*(read(z,i,bf)*r);
    }
    dot=block_sum(dot)/D;
    for(int d=threadIdx.x;d<D;d+=blockDim.x) {
        I i=row*D+d;
        write(dz,i,r*(read(dy,i,bf)*w[d]-read(z,i,bf)*r*dot),bf);
    }
}
extern "C" __global__ void rms_weight(const void* z,const void* dy,const float* rstd,
    float* partial,I rows,I D,I bf) {
    I d=blockIdx.y*blockDim.x+threadIdx.x, first=blockIdx.x*32;
    if(d>=D) return;
    float v=0;
    for(I row=first;row<first+32 && row<rows;row++) {
        I i=row*D+d;
        v+=read(dy,i,bf)*(read(z,i,bf)*rstd[row]);
    }
    partial[blockIdx.x*D+d]=v;
}
