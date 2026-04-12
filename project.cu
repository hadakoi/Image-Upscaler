#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <ctype.h>
#include <string.h>

#define IDX(x,y,w) ((y)*(w)+(x))
#define IDX3(x,y,w,c) (((y)*(w)+(x))*3+(c))

static int ends_with_ppm(const char *s){
    if(!s) return 0;
    size_t len = strlen(s);
    if(len < 4) return 0;
    const char *ext = s + (len - 4);
    return (ext[0] == '.' && (ext[1] == 'p' || ext[1] == 'P') && (ext[2] == 'p' || ext[2] == 'P') && (ext[3] == 'm' || ext[3] == 'M'));
}

static int read_int_pgm(FILE *fp, int *out){
    int c;
    do {
        c = fgetc(fp);
        if (c == '#') {
            while (c != '\n' && c != EOF) {
                c = fgetc(fp);
            }
        }
    } while (isspace(c));

    if (c == EOF) return 0;

    int sign = 1;
    if (c == '-') {
        sign = -1;
        c = fgetc(fp);
    }

    int val = 0;
    while (c != EOF && !isspace(c)) {
        if (c < '0' || c > '9') return 0;
        val = val * 10 + (c - '0');
        c = fgetc(fp);
    }

    if (c != EOF && isspace(c)) {
        ungetc(c, fp);
    }

    *out = val * sign;
    return 1;
}

void read_ppm(const char *filename,unsigned char **data,int *w,int *h){
    FILE *fp=fopen(filename,"rb");
    if(!fp){
        perror("fopen");
        exit(1);
    }

    char format[3]={0};
    if(fscanf(fp,"%2s",format)!=1){
        fprintf(stderr,"Failed to read PPM header\n");
        exit(1);
    }

    if(strcmp(format,"P6")!=0){
        fprintf(stderr,"Unsupported PPM format: %s\n",format);
        exit(1);
    }

    if(!read_int_pgm(fp,w) || !read_int_pgm(fp,h)){
        fprintf(stderr,"Failed to read PPM dimensions\n");
        exit(1);
    }

    int maxval;
    if(!read_int_pgm(fp,&maxval)){
        fprintf(stderr,"Failed to read PPM maxval\n");
        exit(1);
    }

    if(maxval <= 0 || maxval > 255){
        fprintf(stderr,"Unsupported PPM maxval: %d\n",maxval);
        exit(1);
    }

    int count = (*w) * (*h) * 3;
    *data=(unsigned char*)malloc(count);
    if(!*data){
        fprintf(stderr,"Failed to allocate host input\n");
        exit(1);
    }

    int c = fgetc(fp);
    if (c != EOF && !isspace(c)) {
        ungetc(c, fp);
    }

    size_t read = fread(*data,1,count,fp);
    if(read != (size_t)count){
        fprintf(stderr,"Failed to read P6 pixel data\n");
        exit(1);
    }

    fclose(fp);
}

void write_ppm(const char *filename,unsigned char *data,int w,int h){
    FILE *fp=fopen(filename,"wb");
    if(!fp){
        perror("fopen");
        exit(1);
    }

    fprintf(fp,"P6\n");
    fprintf(fp,"%d %d\n",w,h);
    fprintf(fp,"255\n");

    size_t written = fwrite(data,1,(size_t)w*h*3,fp);
    if(written != (size_t)w*h*3){
        fprintf(stderr,"Failed to write PPM data\n");
        exit(1);
    }

    fclose(fp);
}

__global__ void upscale_bilinear(unsigned char *input,unsigned char *output,int in_w,int in_h,int out_w,int out_h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;

    if(x>=out_w||y>=out_h)return;

    float gx=((float)x/(float)out_w)*(in_w-1);
    float gy=((float)y/(float)out_h)*(in_h-1);

    int gxi=(int)gx;
    int gyi=(int)gy;

    float dx=gx-gxi;
    float dy=gy-gyi;

    int x1=gxi;
    int y1=gyi;
    int x2=(gxi+1<in_w)?gxi+1:in_w-1;
    int y2=(gyi+1<in_h)?gyi+1:in_h-1;

    for(int c=0;c<3;c++){
        float c00=input[IDX3(x1,y1,in_w,c)];
        float c10=input[IDX3(x2,y1,in_w,c)];
        float c01=input[IDX3(x1,y2,in_w,c)];
        float c11=input[IDX3(x2,y2,in_w,c)];

        float val=(1-dx)*(1-dy)*c00+dx*(1-dy)*c10+(1-dx)*dy*c01+dx*dy*c11;

        output[IDX3(x,y,out_w,c)]=(unsigned char)val;
    }
}

__global__ void sharpen(unsigned char *input,unsigned char *output,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;

    if(x>=w||y>=h)return;
    if(x==0||y==0||x==w-1||y==h-1){
        for(int c=0;c<3;c++){
            output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
        }
        return;
    }

    int kernel[3][3]={
        {0,-1,0}, {-1,5,-1}, {0,-1,0}
    };

    for(int c=0;c<3;c++){
        int sum=0;

        for(int ky=-1;ky<=1;ky++){
            for(int kx=-1;kx<=1;kx++){
                int px=x+kx;
                int py=y+ky;
                sum+=input[IDX3(px,py,w,c)]*kernel[ky+1][kx+1];
            }
        }

        if(sum<0)sum=0;
        if(sum>255)sum=255;

        output[IDX3(x,y,w,c)]=(unsigned char)sum;
    }
}

__global__ void smooth_gaussian(unsigned char *input,unsigned char *output,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;

    if(x>=w||y>=h)return;
    if(x==0||y==0||x==w-1||y==h-1){
        for(int c=0;c<3;c++){
            output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
        }
        return;
    }

    int kernel[3][3]={
        {1,2,1}, {2,4,2}, {1,2,1}
    };

    for(int c=0;c<3;c++){
        int sum=0;
        for(int ky=-1;ky<=1;ky++){
            for(int kx=-1;kx<=1;kx++){
                int px=x+kx;
                int py=y+ky;
                sum+=input[IDX3(px,py,w,c)]*kernel[ky+1][kx+1];
            }
        }
        int val=sum/16;
        if(val<0)val=0;
        if(val>255)val=255;
        output[IDX3(x,y,w,c)]=(unsigned char)val;
    }
}

__global__ void smooth_mean(unsigned char *input,unsigned char *output,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;

    if(x>=w||y>=h)return;
    if(x==0||y==0||x==w-1||y==h-1){
        for(int c=0;c<3;c++){
            output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
        }
        return;
    }

    for(int c=0;c<3;c++){
        int sum=0;
        for(int ky=-1;ky<=1;ky++){
            for(int kx=-1;kx<=1;kx++){
                int px=x+kx;
                int py=y+ky;
                sum+=input[IDX3(px,py,w,c)];
            }
        }
        int val=sum/9;
        if(val<0)val=0;
        if(val>255)val=255;
        output[IDX3(x,y,w,c)]=(unsigned char)val;
    }
}

__global__ void sobel(unsigned char *input,unsigned char *output,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;

    if(x>=w||y>=h)return;
    if(x==0||y==0||x==w-1||y==h-1){
        for(int c=0;c<3;c++){
            output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
        }
        return;
    }

    float gx_r=0,gx_g=0,gx_b=0;
    float gy_r=0,gy_g=0,gy_b=0;

    gx_r += -1.0f * input[IDX3(x-1,y-1,w,0)] + 1.0f * input[IDX3(x+1,y-1,w,0)];
    gx_r += -2.0f * input[IDX3(x-1,y,w,0)]   + 2.0f * input[IDX3(x+1,y,w,0)];
    gx_r += -1.0f * input[IDX3(x-1,y+1,w,0)] + 1.0f * input[IDX3(x+1,y+1,w,0)];

    gy_r += -1.0f * input[IDX3(x-1,y-1,w,0)] - 2.0f * input[IDX3(x,y-1,w,0)] - 1.0f * input[IDX3(x+1,y-1,w,0)];
    gy_r +=  1.0f * input[IDX3(x-1,y+1,w,0)] + 2.0f * input[IDX3(x,y+1,w,0)] + 1.0f * input[IDX3(x+1,y+1,w,0)];

    gx_g += -1.0f * input[IDX3(x-1,y-1,w,1)] + 1.0f * input[IDX3(x+1,y-1,w,1)];
    gx_g += -2.0f * input[IDX3(x-1,y,w,1)]   + 2.0f * input[IDX3(x+1,y,w,1)];
    gx_g += -1.0f * input[IDX3(x-1,y+1,w,1)] + 1.0f * input[IDX3(x+1,y+1,w,1)];

    gy_g += -1.0f * input[IDX3(x-1,y-1,w,1)] - 2.0f * input[IDX3(x,y-1,w,1)] - 1.0f * input[IDX3(x+1,y-1,w,1)];
    gy_g +=  1.0f * input[IDX3(x-1,y+1,w,1)] + 2.0f * input[IDX3(x,y+1,w,1)] + 1.0f * input[IDX3(x+1,y+1,w,1)];

    gx_b += -1.0f * input[IDX3(x-1,y-1,w,2)] + 1.0f * input[IDX3(x+1,y-1,w,2)];
    gx_b += -2.0f * input[IDX3(x-1,y,w,2)]   + 2.0f * input[IDX3(x+1,y,w,2)];
    gx_b += -1.0f * input[IDX3(x-1,y+1,w,2)] + 1.0f * input[IDX3(x+1,y+1,w,2)];

    gy_b += -1.0f * input[IDX3(x-1,y-1,w,2)] - 2.0f * input[IDX3(x,y-1,w,2)] - 1.0f * input[IDX3(x+1,y-1,w,2)];
    gy_b +=  1.0f * input[IDX3(x-1,y+1,w,2)] + 2.0f * input[IDX3(x,y+1,w,2)] + 1.0f * input[IDX3(x+1,y+1,w,2)];

    float gray_gx = 0.299f * gx_r + 0.587f * gx_g + 0.114f * gx_b;
    float gray_gy = 0.299f * gy_r + 0.587f * gy_g + 0.114f * gy_b;

    float mag = fabsf(gray_gx) + fabsf(gray_gy);
    if(mag > 255.0f) mag = 255.0f;
    unsigned char val = (unsigned char)mag;

    for(int c=0;c<3;c++){
        output[IDX3(x,y,w,c)] = val;
    }
}

void cpu_upscale(unsigned char *input,unsigned char *output,int in_w,int in_h,int out_w,int out_h){
    for(int y=0;y<out_h;y++){
        for(int x=0;x<out_w;x++){
            int src_x=(x*in_w)/out_w;
            int src_y=(y*in_h)/out_h;
            for(int c=0;c<3;c++){
                output[IDX3(x,y,out_w,c)]=input[IDX3(src_x,src_y,in_w,c)];
            }
        }
    }
}

void cpu_smooth_gaussian(unsigned char *input,unsigned char *output,int w,int h){
    int kernel[3][3]={
        {1,2,1}, {2,4,2}, {1,2,1}
    };

    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            if(x==0||y==0||x==w-1||y==h-1){
                for(int c=0;c<3;c++){
                    output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
                }
                continue;
            }
            for(int c=0;c<3;c++){
                int sum=0;
                for(int ky=-1;ky<=1;ky++){
                    for(int kx=-1;kx<=1;kx++){
                        int px=x+kx;
                        int py=y+ky;
                        sum+=input[IDX3(px,py,w,c)]*kernel[ky+1][kx+1];
                    }
                }
                int val=sum/16;
                if(val<0)val=0;
                if(val>255)val=255;
                output[IDX3(x,y,w,c)]=(unsigned char)val;
            }
        }
    }
}

void cpu_smooth_mean(unsigned char *input,unsigned char *output,int w,int h){
    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            if(x==0||y==0||x==w-1||y==h-1){
                for(int c=0;c<3;c++){
                    output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
                }
                continue;
            }
            for(int c=0;c<3;c++){
                int sum=0;
                for(int ky=-1;ky<=1;ky++){
                    for(int kx=-1;kx<=1;kx++){
                        int px=x+kx;
                        int py=y+ky;
                        sum+=input[IDX3(px,py,w,c)];
                    }
                }
                int val=sum/9;
                if(val<0)val=0;
                if(val>255)val=255;
                output[IDX3(x,y,w,c)]=(unsigned char)val;
            }
        }
    }
}

void cpu_sobel(unsigned char *input,unsigned char *output,int w,int h){
    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            if(x==0||y==0||x==w-1||y==h-1){
                for(int c=0;c<3;c++){
                    output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
                }
                continue;
            }

            float gx_r=0,gx_g=0,gx_b=0;
            float gy_r=0,gy_g=0,gy_b=0;

            gx_r += -1.0f * input[IDX3(x-1,y-1,w,0)] + 1.0f * input[IDX3(x+1,y-1,w,0)];
            gx_r += -2.0f * input[IDX3(x-1,y,w,0)]   + 2.0f * input[IDX3(x+1,y,w,0)];
            gx_r += -1.0f * input[IDX3(x-1,y+1,w,0)] + 1.0f * input[IDX3(x+1,y+1,w,0)];

            gy_r += -1.0f * input[IDX3(x-1,y-1,w,0)] - 2.0f * input[IDX3(x,y-1,w,0)] - 1.0f * input[IDX3(x+1,y-1,w,0)];
            gy_r +=  1.0f * input[IDX3(x-1,y+1,w,0)] + 2.0f * input[IDX3(x,y+1,w,0)] + 1.0f * input[IDX3(x+1,y+1,w,0)];

            gx_g += -1.0f * input[IDX3(x-1,y-1,w,1)] + 1.0f * input[IDX3(x+1,y-1,w,1)];
            gx_g += -2.0f * input[IDX3(x-1,y,w,1)]   + 2.0f * input[IDX3(x+1,y,w,1)];
            gx_g += -1.0f * input[IDX3(x-1,y+1,w,1)] + 1.0f * input[IDX3(x+1,y+1,w,1)];

            gy_g += -1.0f * input[IDX3(x-1,y-1,w,1)] - 2.0f * input[IDX3(x,y-1,w,1)] - 1.0f * input[IDX3(x+1,y-1,w,1)];
            gy_g +=  1.0f * input[IDX3(x-1,y+1,w,1)] + 2.0f * input[IDX3(x,y+1,w,1)] + 1.0f * input[IDX3(x+1,y+1,w,1)];

            gx_b += -1.0f * input[IDX3(x-1,y-1,w,2)] + 1.0f * input[IDX3(x+1,y-1,w,2)];
            gx_b += -2.0f * input[IDX3(x-1,y,w,2)]   + 2.0f * input[IDX3(x+1,y,w,2)];
            gx_b += -1.0f * input[IDX3(x-1,y+1,w,2)] + 1.0f * input[IDX3(x+1,y+1,w,2)];

            gy_b += -1.0f * input[IDX3(x-1,y-1,w,2)] - 2.0f * input[IDX3(x,y-1,w,2)] - 1.0f * input[IDX3(x+1,y-1,w,2)];
            gy_b +=  1.0f * input[IDX3(x-1,y+1,w,2)] + 2.0f * input[IDX3(x,y+1,w,2)] + 1.0f * input[IDX3(x+1,y+1,w,2)];

            float gray_gx = 0.299f * gx_r + 0.587f * gx_g + 0.114f * gx_b;
            float gray_gy = 0.299f * gy_r + 0.587f * gy_g + 0.114f * gy_b;

            float mag = fabsf(gray_gx) + fabsf(gray_gy);
            if(mag > 255.0f) mag = 255.0f;
            unsigned char val = (unsigned char)mag;

            for(int c=0;c<3;c++){
                output[IDX3(x,y,w,c)] = val;
            }
        }
    }
}

void cpu_sharpen(unsigned char *input,unsigned char *output,int w,int h){
    int kernel[3][3]={
        {0,-1,0}, {-1,5,-1}, {0,-1,0}
    };

    for(int y=0;y<h;y++){
        for(int x=0;x<w;x++){
            if(x==0||y==0||x==w-1||y==h-1){
                for(int c=0;c<3;c++){
                    output[IDX3(x,y,w,c)]=input[IDX3(x,y,w,c)];
                }
                continue;
            }
            for(int c=0;c<3;c++){
                int sum=0;
                for(int ky=-1;ky<=1;ky++){
                    for(int kx=-1;kx<=1;kx++){
                        int px=x+kx;
                        int py=y+ky;
                        sum+=input[IDX3(px,py,w,c)]*kernel[ky+1][kx+1];
                    }
                }
                if(sum<0)sum=0;
                if(sum>255)sum=255;
                output[IDX3(x,y,w,c)]=(unsigned char)sum;
            }
        }
    }
}

int main(){
    unsigned char *h_input;
    int in_w,in_h;

    char input_path_buf[1024];
    const char *input_path = NULL;
    int scale = 0;

    printf("Enter input .ppm path: ");
    if (scanf(" %[^\n]", input_path_buf) != 1) {
        fprintf(stderr,"You're file should end with .ppm\n");
        return 1;
    }
    if (input_path_buf[0] == '\0' || !ends_with_ppm(input_path_buf)) {
        fprintf(stderr,"You're file should end with .ppm\n");
        return 1;
    }
    input_path = input_path_buf;

    printf("Enter scale 1-8: ");
    if (scanf("%d", &scale) != 1) {
        fprintf(stderr,"scale should be from 1-8\n");
        return 1;
    }
    if (scale < 1 || scale > 8) {
        fprintf(stderr,"scale should be from 1-8\n");
        return 1;
    }

    int smoothing_choice = 0;
    printf("Choose smoothing method:\n1. Gaussian Filter\n2. Mean Filter\n");
    if (scanf("%d", &smoothing_choice) != 1) {
        fprintf(stderr,"Invalid smoothing choice\n");
        return 1;
    }
    if (smoothing_choice != 1 && smoothing_choice != 2) {
        while (smoothing_choice != 1 && smoothing_choice != 2) {
            while(getchar()!='\n');
            printf("Enter a valid option (1-2): ");
            if (scanf("%d", &smoothing_choice) != 1) {
                fprintf(stderr,"Invalid smoothing choice\n");
                return 1;
            }
        }
    }

    int sobel_choice = 0;
    printf("Choose edge detection method:\n1. Sobel Edge Detection\n2. None\n");
    if (scanf("%d", &sobel_choice) != 1) {
        fprintf(stderr,"Invalid edge detection choice\n");
        return 1;
    }
    if (sobel_choice != 1 && sobel_choice != 2) {
        while (sobel_choice != 1 && sobel_choice != 2) {
            while(getchar()!='\n');
            printf("Enter a valid option (1-2): ");
            if (scanf("%d", &sobel_choice) != 1) {
                fprintf(stderr,"Invalid edge detection choice\n");
                return 1;
            }
        }
    }

    read_ppm(input_path,&h_input,&in_w,&in_h);

    int out_w=in_w*scale;
    int out_h=in_h*scale;

    size_t in_size=(size_t)in_w*in_h*3;
    size_t out_size=(size_t)out_w*out_h*3;
    size_t in_bytes=in_size*sizeof(unsigned char);
    size_t out_bytes=out_size*sizeof(unsigned char);

    unsigned char *h_output=(unsigned char*)malloc(out_bytes);
    unsigned char *h_cpu_upscaled=(unsigned char*)malloc(out_bytes);
    unsigned char *h_cpu_smoothed=(unsigned char*)malloc(out_bytes);
    unsigned char *h_cpu_sobel=(unsigned char*)malloc(out_bytes);
    unsigned char *h_cpu_output=(unsigned char*)malloc(out_bytes);
    if(!h_cpu_output||!h_cpu_upscaled||!h_cpu_smoothed||!h_cpu_sobel){
        fprintf(stderr,"Failed to allocate host cpu output\n");
        return 1;
    }

    unsigned char *d_input,*d_upscaled,*d_smoothed,*d_sobel,*d_output;

    cudaMalloc((void**)&d_input,in_bytes);
    cudaMalloc((void**)&d_upscaled,out_bytes);
    cudaMalloc((void**)&d_smoothed,out_bytes);
    cudaMalloc((void**)&d_sobel,out_bytes);
    cudaMalloc((void**)&d_output,out_bytes);

    cudaMemcpy(d_input,h_input,in_bytes,cudaMemcpyHostToDevice);

    dim3 block(16,16);
    dim3 grid((out_w+15)/16,(out_h+15)/16);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    upscale_bilinear<<<grid,block>>>(d_input,d_upscaled,in_w,in_h,out_w,out_h);
    if (smoothing_choice == 1) {
        smooth_gaussian<<<grid,block>>>(d_upscaled,d_smoothed,out_w,out_h);
    } else if (smoothing_choice == 2) {
        smooth_mean<<<grid,block>>>(d_upscaled,d_smoothed,out_w,out_h);
    }
    if (sobel_choice == 1) {
        sobel<<<grid,block>>>(d_smoothed,d_sobel,out_w,out_h);
        sharpen<<<grid,block>>>(d_sobel,d_output,out_w,out_h);
    } else if (sobel_choice == 2) {
        sharpen<<<grid,block>>>(d_smoothed,d_output,out_w,out_h);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpu_ms = 0.0f;
    cudaEventElapsedTime(&gpu_ms, start, stop);

    cudaMemcpy(h_output,d_output,out_bytes,cudaMemcpyDeviceToHost);

    clock_t cpu_start = clock();
    cpu_upscale(h_input,h_cpu_upscaled,in_w,in_h,out_w,out_h);
    if (smoothing_choice == 1) {
        cpu_smooth_gaussian(h_cpu_upscaled,h_cpu_smoothed,out_w,out_h);
    } else if (smoothing_choice == 2) {
        cpu_smooth_mean(h_cpu_upscaled,h_cpu_smoothed,out_w,out_h);
    }
    if (sobel_choice == 1) {
        cpu_sobel(h_cpu_smoothed,h_cpu_sobel,out_w,out_h);
        cpu_sharpen(h_cpu_sobel,h_cpu_output,out_w,out_h);
    } else if (sobel_choice == 2) {
        cpu_sharpen(h_cpu_smoothed,h_cpu_output,out_w,out_h);
    }
    clock_t cpu_end = clock();
    double cpu_ms = ((double)(cpu_end - cpu_start)) * 1000.0 / CLOCKS_PER_SEC;

    write_ppm("output_GPU.ppm",h_output,out_w,out_h);
    write_ppm("output_CPU.ppm",h_cpu_output,out_w,out_h);

    printf("Processing steps: Upscaled");
    if (smoothing_choice == 1) {
        printf(" + Gaussian");
    } else if (smoothing_choice == 2) {
        printf(" + Mean");
    }
    printf(" + Sharpened");
    if (sobel_choice == 1) {
        printf(" + Sobel Edge");
    } else if (sobel_choice == 2) {
        printf(" + Edge Detection");
    }
    printf(" image saved\n");
    printf("GPU time (ms): %.3f\n", gpu_ms);
    printf("CPU time (ms): %.3f\n", cpu_ms);
    if (gpu_ms > 0.0f) {
        printf("Speedup (CPU/GPU): %.2f\n", cpu_ms / gpu_ms);
    }

    free(h_input);
    free(h_output);
    free(h_cpu_upscaled);
    free(h_cpu_smoothed);
    free(h_cpu_sobel);
    free(h_cpu_output);

    cudaFree(d_input);
    cudaFree(d_upscaled);
    cudaFree(d_smoothed);
    cudaFree(d_sobel);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
