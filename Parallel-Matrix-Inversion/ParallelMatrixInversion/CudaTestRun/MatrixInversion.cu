
#include "../DatasetReader.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

using namespace std;

const double PIVOT_TOLERANCE = 1e-10;
const double VALIDATION_TOLERANCE = 1e-8;

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t status = (call);                          \
        if (status != cudaSuccess) {                          \
            cerr << "CUDA error " << static_cast<int>(status) \
                 << " at " << #call << '\n'                   \
                 << cudaGetErrorString(status) << '\n';       \
            return 1;                                         \
        }                                                     \
    } while (0)

// Automatically release GPU memory.
template <typename T>
struct DeviceBuffer
{
    T* data = nullptr;

    ~DeviceBuffer()
    {
        if (data != nullptr) {
            cudaFree(data);
        }
    }
};


// KERNEL 1: Find the largest absolute pivot using GPU reduction


__global__ void findPivot(
    const double* matrix,
    int n,
    int width,
    int k,
    int* pivotIndex,
    double* pivotValue,
    int* errorFlag,
    double tolerance)
{
    __shared__ double values[256];
    __shared__ int indices[256];

    int tid = threadIdx.x;

    double localMax = -1.0;
    int localIndex = k;

    if (*errorFlag != 0) {
        return;
    }

    for (int row = k + tid; row < n; row += blockDim.x) {

        double value = fabs(matrix[row * width + k]);

        if (value > localMax ||
            (value == localMax && row < localIndex)) {

            localMax = value;
            localIndex = row;
        }
    }

    values[tid] = localMax;
    indices[tid] = localIndex;

    __syncthreads();

    // Parallel reduction.
    for (int stride = blockDim.x / 2;
        stride > 0;
        stride /= 2) {

        if (tid < stride) {

            double otherValue = values[tid + stride];
            int otherIndex = indices[tid + stride];

            if (otherValue > values[tid] ||
                (otherValue == values[tid] &&
                    otherIndex < indices[tid])) {

                values[tid] = otherValue;
                indices[tid] = otherIndex;
            }
        }

        __syncthreads();
    }

    if (tid == 0) {

        int selectedRow = indices[0];

        double selectedValue =
            matrix[selectedRow * width + k];

        if (!isfinite(selectedValue) ||
            fabs(selectedValue) < tolerance) {

            *errorFlag = k + 1;
            return;
        }

        *pivotIndex = selectedRow;
        *pivotValue = selectedValue;
    }
}


// KERNEL 2: Swap and normalize the pivot row


__global__ void swapAndNormalize(
    double* matrix,
    int width,
    int k,
    const int* pivotIndex,
    const double* pivotValue,
    const int* errorFlag)
{
    if (*errorFlag != 0) {
        return;
    }

    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= width) {
        return;
    }

    int pivot = *pivotIndex;
    double divisor = *pivotValue;

    int currentPosition = k * width + col;
    int pivotPosition = pivot * width + col;

    double value = matrix[pivotPosition];

    if (pivot != k) {
        matrix[pivotPosition] = matrix[currentPosition];
    }

    matrix[currentPosition] = value / divisor;
}


// KERNEL 3: Save elimination factors


__global__ void saveFactors(
    const double* matrix,
    double* factors,
    int n,
    int width,
    int k,
    const int* errorFlag)
{
    if (*errorFlag != 0) {
        return;
    }

    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n) {
        return;
    }

    factors[row] = (row == k)
        ? 0.0
        : matrix[row * width + k];
}

// ============================================================
// KERNEL 4: 2D parallel row elimination
// ============================================================

__global__ void eliminateRows2D(
    double* matrix,
    const double* factors,
    int n,
    int width,
    int k,
    const int* errorFlag)
{
    if (*errorFlag != 0) {
        return;
    }

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= n || col >= width || row == k) {
        return;
    }

    double factor = factors[row];

    if (factor == 0.0) {
        return;
    }

    int position = row * width + col;

    double pivotElement = matrix[k * width + col];

    matrix[position] -= factor * pivotElement;
}

// ============================================================
// Maximum Residual Calculation
// ============================================================

bool calculateResidual(
    const vector<double>& original,
    const vector<double>& inverse,
    int n,
    double& maxResidual)
{
    maxResidual = 0.0;

    for (int row = 0; row < n; ++row) {

        for (int col = 0; col < n; ++col) {

            double sum = 0.0;

            for (int k = 0; k < n; ++k) {

                sum += original[row * n + k] *
                    inverse[k * n + col];
            }

            if (!isfinite(sum)) {
                return false;
            }

            double expected = (row == col) ? 1.0 : 0.0;

            double residual = fabs(sum - expected);

            if (residual > maxResidual) {
                maxResidual = residual;
            }
        }
    }

    return true;
}

// ============================================================
// MAIN PROGRAM
// ============================================================

int main(int argc, char** argv)
{
    cout << "CUDA PARALLEL MATRIX INVERSION\n";

    int n;
    vector<double> original;

    // Load external dataset.
    if (!loadDataset(argc, argv, n, original)) {
        return 1;
    }

    if (n <= 0) {
        cerr << "Invalid matrix size.\n";
        return 1;
    }

    int width = 2 * n;

    size_t matrixSize =
        static_cast<size_t>(n) * n;

    size_t augmentedSize =
        static_cast<size_t>(n) * width;

    size_t bytes =
        augmentedSize * sizeof(double);

    vector<double> augmented(augmentedSize, 0.0);
    vector<double> inverse(matrixSize);

    // Construct augmented matrix [A | I].
    for (int row = 0; row < n; ++row) {

        for (int col = 0; col < n; ++col) {

            augmented[row * width + col] =
                original[row * n + col];
        }

        augmented[row * width + n + row] = 1.0;
    }

    // Check CUDA device.
    int deviceCount = 0;

    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0) {

        cerr << "No CUDA-capable GPU was detected.\n";
        return 1;
    }

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp deviceProperties;

    CUDA_CHECK(cudaGetDeviceProperties(
        &deviceProperties, 0));

    cout << "GPU Device: "
        << deviceProperties.name << '\n';

    // GPU memory allocation.
    DeviceBuffer<double> deviceMatrix;
    DeviceBuffer<double> deviceFactors;
    DeviceBuffer<double> devicePivotValue;

    DeviceBuffer<int> devicePivotIndex;
    DeviceBuffer<int> deviceErrorFlag;

    CUDA_CHECK(cudaMalloc(
        &deviceMatrix.data, bytes));

    CUDA_CHECK(cudaMalloc(
        &deviceFactors.data,
        static_cast<size_t>(n) * sizeof(double)));

    CUDA_CHECK(cudaMalloc(
        &devicePivotValue.data, sizeof(double)));

    CUDA_CHECK(cudaMalloc(
        &devicePivotIndex.data, sizeof(int)));

    CUDA_CHECK(cudaMalloc(
        &deviceErrorFlag.data, sizeof(int)));

    CUDA_CHECK(cudaMemset(
        deviceErrorFlag.data, 0, sizeof(int)));

    // 1D kernel configuration.
    const int threadsPerBlock = 256;

    int columnBlocks =
        (width + threadsPerBlock - 1) /
        threadsPerBlock;

    int rowBlocks =
        (n + threadsPerBlock - 1) /
        threadsPerBlock;

    // 2D kernel configuration.
    dim3 block2D(32, 8);

    dim3 grid2D(
        (width + block2D.x - 1) / block2D.x,
        (n + block2D.y - 1) / block2D.y
    );

    // Complete initialization before timing.
    CUDA_CHECK(cudaDeviceSynchronize());

    
    // START EXECUTION TIMER
    
    auto start = chrono::steady_clock::now();

    // Copy augmented matrix to GPU only once.
    CUDA_CHECK(cudaMemcpy(
        deviceMatrix.data,
        augmented.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));

    // Gauss-Jordan Elimination.
    for (int k = 0; k < n; ++k) {

        // Step 1: Find pivot on GPU.
        findPivot << <1, threadsPerBlock >> > (
            deviceMatrix.data,
            n,
            width,
            k,
            devicePivotIndex.data,
            devicePivotValue.data,
            deviceErrorFlag.data,
            PIVOT_TOLERANCE
            );

        CUDA_CHECK(cudaGetLastError());

        // Step 2: Swap and normalize pivot row.
        swapAndNormalize << <columnBlocks, threadsPerBlock >> > (
            deviceMatrix.data,
            width,
            k,
            devicePivotIndex.data,
            devicePivotValue.data,
            deviceErrorFlag.data
            );

        CUDA_CHECK(cudaGetLastError());

        // Step 3: Save factors to prevent race conditions.
        saveFactors << <rowBlocks, threadsPerBlock >> > (
            deviceMatrix.data,
            deviceFactors.data,
            n,
            width,
            k,
            deviceErrorFlag.data
            );

        CUDA_CHECK(cudaGetLastError());

        // Step 4: Parallel elimination using 2D threads.
        eliminateRows2D << <grid2D, block2D >> > (
            deviceMatrix.data,
            deviceFactors.data,
            n,
            width,
            k,
            deviceErrorFlag.data
            );

        CUDA_CHECK(cudaGetLastError());
    }

    // Check whether the matrix is singular.
    int errorFlag = 0;

    CUDA_CHECK(cudaMemcpy(
        &errorFlag,
        deviceErrorFlag.data,
        sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    if (errorFlag != 0) {

        cerr << "Matrix is singular or numerically singular "
            << "at pivot " << errorFlag << ".\n";

        return 1;
    }

    // Copy final augmented matrix back only once.
    CUDA_CHECK(cudaMemcpy(
        augmented.data(),
        deviceMatrix.data,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    // Extract inverse matrix.
    for (int row = 0; row < n; ++row) {

        for (int col = 0; col < n; ++col) {

            inverse[row * n + col] =
                augmented[row * width + n + col];
        }
    }

    
    // END EXECUTION TIMER
    

    auto end = chrono::steady_clock::now();

    double seconds =
        chrono::duration<double>(end - start).count();

    // Validate the inverse matrix.
    double maxResidual;

    bool finiteResult = calculateResidual(
        original,
        inverse,
        n,
        maxResidual
    );

    bool passed =
        finiteResult &&
        maxResidual <= VALIDATION_TOLERANCE;

    // Display inverse matrix for small datasets.
    if (n <= 10) {

        cout << "\nInverse Matrix:\n"
            << fixed << setprecision(5);

        for (int row = 0; row < n; ++row) {

            for (int col = 0; col < n; ++col) {

                cout << setw(12)
                    << inverse[row * n + col];
            }

            cout << '\n';
        }
    }
    else {

        cout << "\nInverse matrix display omitted "
            << "for large input.\n";
    }

    // Display maximum residual.
    if (finiteResult) {

        cout << "\nMaximum Residual: "
            << scientific
            << setprecision(6)
            << maxResidual << '\n';
    }
    else {

        cout << "\nMaximum Residual: "
            << "non-finite result\n";
    }

    cout << "Validation: "
        << (passed ? "PASSED" : "FAILED")
        << '\n';

    cout << "CUDA Execution Time: "
        << fixed
        << setprecision(6)
        << seconds
        << " seconds\n";

    return passed ? 0 : 1;
}
