## CUDA Configuration and Execution

Different NVIDIA GPUs have different Compute Capabilities. Therefore, the CUDA Code Generation setting may need to be configured according to the GPU installed on the computer to ensure compatibility and successful execution.

### Step 1: Open Project Properties

1. Open `ParallelMatrixInversion.sln` using Microsoft Visual Studio.
2. In Solution Explorer, right-click the `CudaTestRun` project.
3. Select **Properties**.

### Step 2: Configure the Project

Set the following options:

- **Configuration:** All Configurations
- **Platform:** x64

### Step 3: Configure CUDA Code Generation

Navigate to:

`Configuration Properties → CUDA C/C++ → Device → Code Generation`

Select the appropriate Code Generation value based on your NVIDIA GPU.

| GPU | Architecture | Compute Capability | Code Generation |
|---|---|---|---|
| GTX 1650 | Turing | 7.5 | `compute_75,sm_75` |
| RTX 2060 | Turing | 7.5 | `compute_75,sm_75` |
| RTX 3050 | Ampere | 8.6 | `compute_86,sm_86` |
| RTX 3060 | Ampere | 8.6 | `compute_86,sm_86` |
| RTX 4050 | Ada Lovelace | 8.9 | `compute_89,sm_89` |
| RTX 4060 | Ada Lovelace | 8.9 | `compute_89,sm_89` |
| RTX 5060 | Blackwell | 12.0 | `compute_120,sm_120` |

For example, if your computer uses an NVIDIA GeForce RTX 4060, set the Code Generation value to:

```text
compute_89,sm_89
```

Alternatively, to support multiple GPU architectures, enter the following values:

```text
compute_75,sm_75;compute_86,sm_86;compute_89,sm_89;compute_120,sm_120
```

Ensure that the installed CUDA Toolkit supports all the specified architectures. Compute Capability 12.0 requires CUDA Toolkit 12.8 or a compatible newer version.

Click **Apply**, followed by **OK**, to save the configuration.

### Step 4: Clean and Rebuild the Solution

After modifying the Code Generation settings, perform the following steps:

1. Navigate to **Build → Clean Solution**.
2. Navigate to **Build → Rebuild Solution**.
3. Ensure that the compilation completes successfully without errors.

### Step 5: Execute the CUDA Program

Open PowerShell or Terminal and navigate to the executable directory:

```powershell
cd "C:\ParallelMatrixInversion_Code\ParallelMatrixInversion\x64\Release"
```

Execute the CUDA program with the dataset file path as an argument:

```powershell
.\CudaTestRun.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
```

Replace the dataset file path with the actual location of the dataset on your computer. Other matrix sizes can be tested by specifying the corresponding dataset file.

### Step 6: Verify GPU and CUDA Compatibility (Optional)

To check the installed NVIDIA GPU:

```powershell
nvidia-smi
```

To check the GPU Compute Capability:

```powershell
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

To check the installed CUDA Toolkit version:

```powershell
nvcc --version
```

To check the GPU architectures supported by the installed CUDA compiler:

```powershell
nvcc --list-gpu-code
```

### Important Notes

- Ensure that a compatible NVIDIA GPU, NVIDIA driver, CUDA Toolkit and Microsoft Visual Studio C++ development environment are installed.
- The Code Generation settings are stored in the `CudaTestRun.vcxproj` file.
- The `.vs`, `x64` and `x86` directories are excluded from the GitHub repository because they contain automatically generated files.
- Users must rebuild the project after downloading it from GitHub to generate the executable files.
- The executable and dataset paths provided above are examples and should be adjusted according to the actual directory structure on the user's computer.
- If the CUDA program fails to execute due to GPU architecture incompatibility, update the Code Generation settings and rebuild the solution.

Before using the command line,do the step :
1.Right click the project and click the terminal or  go to view and click the terminal
2.Go to Build and click the Build Solution
3.cd ..\x64\Release or cd "C:\Parallel-Matrix-Inversion\ParallelMatrixInversion\x64\Release"

Command line in the terminal
1. Sequential
.\SequentialInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"


2. OpenMP
.\OpenMPInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt" 3 4


- 3：Repeat Test（Repeats）
- 4：Threads of numbers
  
3. MPI
mpiexec -n 4 .\MPIInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"


- -n 4：using 4  Processes。
4. CUDA
.\CudaTestRun.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"

Command for  Run 10 time
1. Sequential — Run 10 Times
for ($i=1; $i -le 10; $i++) {
    Write-Host "`nTrial $i"
    .\SequentialInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
}


2. OpenMP — Run 10 Times
OpenMP Code already support Repeats Trials so not  need to Loop。
.\OpenMPInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt" 10 4
10 - Repeat Trial of 10 time
4  - 4 process


- 10 = Repeats Trial
- 4 = OpenMP Threads
  program will automate calculate OpenMP Total Average Execution Time。
3. MPI — Run 10 Times
for ($i=1; $i -le 10; $i++) {
    Write-Host "`nTrial $i"
    mpiexec -n 4 .\MPIInversion.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
}

If want to change the matrix size?
"C:\Matrix_Datasets\dataset\matrix_128.txt" change to -> "C:\Matrix_Datasets\dataset\matrix_256.txt" or else

Based on your path ,if your path is storing in the C Drive ,you can follow the path. If else, please check you path , copy your path that install the Matrix_Datasets.
Then for behind that matrix_128.txt in ..\ matrix_128.txt" is based on the downloaded name is what?
For Example : 
you download 1138_bus.tar.gz so will become ..\1138_bus.tar.gz .


4. CUDA — Run 10 Times
for ($i=1; $i -le 10; $i++) {
    Write-Host "`nTrial $i"
    .\CudaTestRun.exe "C:\Matrix_Datasets\dataset\matrix_128.txt"
}
## Reproduce the benchmark

Open `ParallelMatrixInversion.sln` in Visual Studio 2022 and build the solution in **Release x64**. Python 3.9+, Microsoft MPI, and the CUDA Toolkit are required to run all four implementations.

In Developer PowerShell, change to the folder containing `ParallelMatrixInversion.sln`. Run the following commands:

```powershell
$mpi = "$env:ProgramFiles\Microsoft MPI\Bin\mpiexec.exe"
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'

python .\benchmark_public.py --manifest .\datasets-100-20261209-201802.csv --bin .\x64\Release --out ".\results-main-$stamp" --mpiexec "$mpi" --workers 4 --trials 1 --timeout 600

python .\benchmark_public.py --manifest .\datasets-supplement-20261209-210414.csv --bin .\x64\Release --out ".\results-supplement-$stamp" --mpiexec "$mpi" --workers 4 --trials 1 --timeout 600

python .\benchmark_public.py --manifest .\datasets-backup-20261209-210653.csv --bin .\x64\Release --out ".\results-backup-$stamp" --mpiexec "$mpi" --workers 4 --trials 1 --timeout 600
```

The script downloads the public SuiteSparse Matrix Collection archives from GitHub and records the timing and validation status in `results.csv`. Detailed program output is saved in `console.log`.

The three batches tested 116 distinct matrices. All four implementations passed validation on the same 100 matrices. The performance comparison uses those 100 matrices. The failed runs are retained in the raw results.

## Manual Testing (Optional)

Use this test to enter a small matrix by hand and compare the results from
Sequential, OpenMP, MPI, and CUDA using the same input.

### Step 1: Build the solution in Release x64

1. Open `ParallelMatrixInversion.sln` in Visual Studio.
2. Select **Release** as the solution configuration and **x64** as the platform.
3. Select **Build → Build Solution**.
4. Open Developer PowerShell in the folder containing `ParallelMatrixInversion.sln`.
5. Go to the Release output folder:

```powershell
cd .\x64\Release
```

### Step 2: Enter a test matrix

Paste the entire block below into Developer PowerShell. Enter the matrix size
`N`, followed by `N` rows of `N` space-separated numbers. The script saves the
matrix as a temporary text file.

```powershell
$matrix = Join-Path $env:TEMP 'manual_matrix.txt'
$n = [int](Read-Host 'Enter matrix size N')
$lines = @("$n")

for ($row = 1; $row -le $n; $row++) {
    $lines += (Read-Host "Enter row $row with $n numbers")
}

$lines | Set-Content -LiteralPath $matrix -Encoding ASCII
```

To use the 2 × 2 example from the presentation, enter:

| Prompt | Input |
|---|---|
| Enter matrix size N | `2` |
| Enter row 1 with 2 numbers | `4 7` |
| Enter row 2 with 2 numbers | `2 6` |

### Step 3: Run the four implementations

Run the commands one at a time in the **same PowerShell session**. Each
command uses the matrix saved in Step 2.

**Sequential**

```powershell
.\SequentialInversion.exe "$matrix"
```

**OpenMP**

```powershell
.\OpenMPInversion.exe "$matrix"
```

When prompted for the number of OpenMP threads, enter `4`.

**MPI**

```powershell
& "$env:ProgramFiles\Microsoft MPI\Bin\mpiexec.exe" -n 4 .\MPIInversion.exe "$matrix"
```

This command uses four MPI processes. If Microsoft MPI is installed in a
different location, use the actual path to `mpiexec.exe`.

**CUDA**

```powershell
.\CudaTestRun.exe "$matrix"
```

### Step 4: Check the results

For the 2 × 2 test case, the expected inverse is:

```text
 0.6  -0.7
-0.2   0.4
```

Check that each implementation reports `PASSED`. If the program displays
the inverse, compare its entries with the values above. Repeat Step 2 to
test a different matrix.

This small test checks correctness. See the benchmark section for the
performance comparison across the 100 validated matrices.
