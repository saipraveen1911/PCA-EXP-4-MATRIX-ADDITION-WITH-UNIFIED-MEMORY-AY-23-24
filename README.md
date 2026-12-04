# PCA-EXP-4-MATRIX-ADDITION-WITH-UNIFIED-MEMORY AY 23-24
<h3>AIM:</h3>
<h3>ENTER YOUR NAME Sai Praveen C
<h3>ENTER YOUR REGISTER NO 212225230239
<h3>EX. NO 04
<h3>DATE 04/12/2026
<h1> <align=center> MATRIX ADDITION WITH UNIFIED MEMORY </h3>
  Refer to the program sumMatrixGPUManaged.cu. Would removing the memsets below affect performance? If you can, check performance with nvprof or nvvp.</h3>

## AIM:
To perform Matrix addition with unified memory and check its performance with nvprof.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
## PROCEDURE:
1.	Setup Device and Properties
Initialize the CUDA device and get device properties.
2.	Set Matrix Size: Define the size of the matrix based on the command-line argument or default value.
Allocate Host Memory
3.	Allocate memory on the host for matrices A, B, hostRef, and gpuRef using cudaMallocManaged.
4.	Initialize Data on Host
5.	Generate random floating-point data for matrices A and B using the initialData function.
6.	Measure the time taken for initialization.
7.	Compute Matrix Sum on Host: Compute the matrix sum on the host using sumMatrixOnHost.
8.	Measure the time taken for matrix addition on the host.
9.	Invoke Kernel
10.	Define grid and block dimensions for the CUDA kernel launch.
11.	Warm-up the kernel with a dummy launch for unified memory page migration.
12.	Measure GPU Execution Time
13.	Launch the CUDA kernel to compute the matrix sum on the GPU.
14.	Measure the execution time on the GPU using cudaDeviceSynchronize and timing functions.
15.	Check for Kernel Errors
16.	Check for any errors that occurred during the kernel launch.
17.	Verify Results
18.	Compare the results obtained from the GPU computation with the results from the host to ensure correctness.
19.	Free Allocated Memory
20.	Free memory allocated on the device using cudaFree.
21.	Reset Device and Exit
22.	Reset the device using cudaDeviceReset and return from the main function.

## PROGRAM:

```
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 1024

// Initialize matrix with random values
void initialData(float *ip, int size)
{
    for (int i = 0; i < size; i++)
        ip[i] = (float)(rand() % 100);
}

// Matrix addition on CPU
void sumMatrixOnHost(float *A, float *B, float *C, int size)
{
    for (int i = 0; i < size; i++)
        C[i] = A[i] + B[i];
}

// CUDA kernel for matrix addition
__global__ void sumMatrixOnGPU(float *A, float *B, float *C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size)
        C[idx] = A[idx] + B[idx];
}

// Verify GPU result
void checkResult(float *hostRef, float *gpuRef, int size)
{
    for (int i = 0; i < size; i++)
    {
        if (abs((int)(hostRef[i] - gpuRef[i])) > 0)
        {
            printf("Results do not match!\n");
            return;
        }
    }
    printf("Results match successfully!\n");
}

int main()
{
    int size = N * N;
    size_t bytes = size * sizeof(float);

    float *A, *B, *hostRef, *gpuRef;

    // Allocate unified memory
    cudaMallocManaged(&A, bytes);
    cudaMallocManaged(&B, bytes);
    cudaMallocManaged(&hostRef, bytes);
    cudaMallocManaged(&gpuRef, bytes);

    // Initialize matrices
    initialData(A, size);
    initialData(B, size);

    // Matrix addition on CPU
    sumMatrixOnHost(A, B, hostRef, size);

    // Kernel configuration
    int threads = 256;
    int blocks = (size + threads - 1) / threads;

    // Warm-up kernel
    sumMatrixOnGPU<<<blocks, threads>>>(A, B, gpuRef, size);
    cudaDeviceSynchronize();

    // GPU execution
    sumMatrixOnGPU<<<blocks, threads>>>(A, B, gpuRef, size);
    cudaDeviceSynchronize();

    // Check results
    checkResult(hostRef, gpuRef, size);

    printf("Matrix Size: %d x %d\n", N, N);
    printf("Matrix Addition Completed Successfully!\n");

    // Free unified memory
    cudaFree(A);
    cudaFree(B);
    cudaFree(hostRef);
    cudaFree(gpuRef);

    cudaDeviceReset();

    return 0;
}
```

## OUTPUT:

<img width="1136" height="737" alt="image" src="https://github.com/user-attachments/assets/f9caa104-784b-4ec8-a266-81eb6ca6530e" />

## RESULT:
Thus the program has been executed by using unified memory. It is observed that removing memset function has given less/more_______________time.
