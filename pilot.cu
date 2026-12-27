// MIT, 2026 FCC benchmark contributors. Single public CUDA correctness check.
// One thread per reciprocal point. Six projectors, symmetric Jacobi rotations.
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
struct Values { double field[9]; };
constexpr int N=8, count=N*N*N;
__device__ double weight(double q){
    double a=2*sin(3.14159265358979323846*q/N);
    return a*a;
}
__global__ void sample(Values *out) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    int i=id/(N*N),j=(id/N)%N,k=id%N;
    const double temp[]={.04,.08,.16,.32,1.,5.};
    double w[]={weight(i+.5),weight(j+.5),weight(k+.5),weight(i-j),weight(i-k),weight(j-k)};
    const int basis[][3]={{0,1,1},{1,0,1},{1,1,0},{-1,1,0},{-1,0,1},{0,-1,1}};
    double m[3][3]={};
    for(int b=0;b<6;b++) for(int r=0;r<3;r++)for(int c=0;c<3;c++)
        m[r][c]+=.5*w[b]*basis[b][r]*basis[b][c];
    for(int sweep=0;sweep<12;sweep++) for(int p=0;p<2;p++)for(int q=p+1;q<3;q++){
        double v=m[p][q]; if(fabs(v)<1.e-16)continue;
        double z=(m[q][q]-m[p][p])/(2*v);
        double t=copysign(1.,z)/(fabs(z)+hypot(z,1.));
        double c=1/sqrt(1+t*t),s=t*c;
        int r=3-p-q;
        double x=m[r][p],y=m[r][q];
        m[r][p]=m[p][r]=c*x-s*y;
        m[r][q]=m[q][r]=s*x+c*y;
        m[p][p]-=t*v;m[q][q]+=t*v;
        m[p][q]=m[q][p]=0;
    }
    Values val={};
    for(int a=0;a<3;a++){
        double l=m[a][a],f=sqrt(l);
        val.field[0]+=l;val.field[1]+=l*l;val.field[2]+=.5*f;
        for(int j=0;j<6;j++){
            double x=f/temp[j];double y=x/(2*sinh(x/2));val.field[3+j]+=y*y;
        }
    }
    out[id]=val;
}
#define CHECK(stmt) do{auto e=(stmt);if(e!=cudaSuccess){std::fprintf(stderr,"%s\n",cudaGetErrorString(e));return 2;}}while(0)
int main(){
    cudaDeviceProp dev{};CHECK(cudaGetDeviceProperties(&dev,0));
    Values *gpu,v[count];
    CHECK(cudaMalloc(&gpu,sizeof v));
    sample<<<(count+127)/128,128>>>(gpu);
    CHECK(cudaGetLastError());CHECK(cudaMemcpy(v,gpu,sizeof v,cudaMemcpyDeviceToHost));CHECK(cudaFree(gpu));
    std::printf("Device %s\nFCC008",dev.name);
    for(int a=0;a<9;a++){
        double sum=0;
        for(auto &row:v)sum+=row.field[a];
        if(!std::isfinite(sum))return 3;
        std::printf(" %.17g",sum/count);
    }
    std::printf("\n");
}
