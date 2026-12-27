# FCC heat capacity convergence benchmark

This is a self-contained MIT-licensed numerical experiment. It asks how a reciprocal-space mesh resolves the low-temperature heat capacity of a dimensionless face-centered cubic crystal as the transverse spring stiffness changes. All inputs are synthetic. No external files, credentials or network access are used at runtime.

## Local replay

Use Python 3.12. The worker, job generator, deterministic verifier and independent small-mesh Jacobi calculation use only the Python standard library. Run from this directory. Generated ZIP paths must be new. The six small pilot jobs are already bundled.

```bash
python3 -B -m unittest -v test_public
python3 -B campaign.py verify pilot.zip results.zip --jacobi
python3 -B campaign.py generate demonstration.zip --meshes 8 12 16 --shears 0 100
python3 -B campaign.py run demonstration.zip demonstration-output.zip
python3 -B campaign.py verify demonstration.zip demonstration-output.zip --jacobi
```

In a single job's working directory the worker reads job.json and writes result.json atomically. It accepts only the model name fcc-heat-v1, an integer mesh from 4 through 320 and an integer shear_permille from 0 through 1000. Job names encode both parameters. The generator stores a separate directory for each job. Local output filenames use batch number zero, reserved here for offline results. The verifier matches downloaded result names to exact input identities without unpacking the archive. A local point budget defaults to 50 million per invocation.

## Equations

Take unit mass, unit longitudinal stiffness, and reduced units ℏ = k_B = 1. Primitive vectors in units of half the conventional cell length are (0,1,1), (1,0,1) and (1,1,0). Of the twelve nearest neighbors, take the three positive primitive directions and three pairwise differences as representatives of opposite pairs. For a fractional reciprocal coordinate q, integer offset s, unit Cartesian direction d, and stiffness ratio t = shear_permille/1000, each pair contributes

```
D_s(q) = 4 sin²(π q·s) [t I + (1 − t) d dᵀ]
```

The eigenvalues of the summed matrix are the squared angular frequencies. The worker uses trigonometric roots of a cubic. The Brillouin-zone integral uses a product midpoint rule over one reciprocal primitive cell, avoiding the translational singularity at Γ. Per atom, the zero-point energy is the mesh average of half the sum of three frequencies. For each frequency ω at temperature T, the heat capacity contribution is [x/(2 sinh(x/2))]² with x = ω/T. Reduced temperatures are 0.04, 0.08, 0.16, 0.32, 1 and 5.

Two analytic checks follow from discrete Fourier orthogonality. Each bond factor has mean 2 and variance 2. Distinct unoriented bonds have zero covariance. The mean matrix is 4(1+2t)I. Thus the average trace is 12(1+2t) and the average trace of the matrix square is 48(1+2t)² + 12(1+2t²). These moments check the full grid independently of the temperature sum.

## Validation and limits

- Every job and result carries a digest over canonical JSON. Digests detect accidental changes and are not signatures. The default verifier also reconstructs the expected output on the trusted host. It rejects altered values even with a recalculated digest. A mismatch after rounding to twelve decimal places should be investigated on different math libraries.
- The --jacobi option independently assembles Cartesian matrices from the primitive vectors, uses Jacobi rotations and an exponential form of the heat capacity. This path is limited to meshes through 40. The allowed maximum absolute discrepancy is 10⁻⁹.
- An optional local reference for larger meshes uses NumPy and LAPACK. The command below recalculates the full 256³ mesh. The separate plain Python verifier performs strict replay, which may require several minutes.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B reference_numpy.py scale-proof/job.json scale-proof/result.json
python3 -B verify.py scale-proof/job.json scale-proof/result.json
```

The six jobs in verification.json cover 12,672 q points. The largest discrepancy between the two pilot solvers was 4.86 × 10⁻¹³ or less. In the zero-transverse-stiffness case at T = 0.04, mesh 8 gave 0.000380711 and mesh 16 gave 0.000581629. The 256³ value was about 0.000579734. Agreement of two solvers at a fixed mesh does not establish integration accuracy. The model excludes electronic contributions, thermal expansion, disorder and anharmonicity. No specific material or experimental measurement is represented.

## Local scale check

A separate single-process Python 3.12.16 run covered all 16,777,216 points of a 256³ grid at zero transverse stiffness. Wall time was 171.24 seconds. Peak worker resident memory was 10,496 KiB on this Linux host. A NumPy 2.3.5 calculation independently assembled matrices and evaluated every point. Maximum absolute disagreement among the zero-point energy and six heat capacities was below 10⁻⁹. The scale-proof directory preserves both calculations and measured timing. The scale test uses this independent comparison and moment checks. Strict re-execution was performed on the six pilot jobs.

## Container and volunteer-computing scope

The included Dockerfile targets the [BUDA application interface](https://github.com/BOINC/boinc/wiki/BUDA-apps). The container starts in /app with worker.py and job.json mounted there. The Dockerfile intentionally contains no COPY instruction. The worker requires one CPU and no command-line arguments. The input name is job.json and the output name is result.json. The ZIP directory layout follows [BOINC's batch documentation](https://github.com/BOINC/boinc/wiki/BUDA-job-submission). The short local pilot is intended only for testing.

For a local container smoke test on a machine with Docker, start in this directory. The first command can download the Python base image. The running worker uses an isolated directory with networking disabled.

```bash
docker build -t fcc-heat-local .
work=$(mktemp -d)
cp worker.py "$work/"
printf '%s\n' '{"model":"fcc-heat-v1","mesh":12,"shear_permille":100}' > "$work/job.json"
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$work:/app" fcc-heat-local
python3 -B verify.py "$work/job.json" "$work/result.json" --jacobi
```

Two independent Linux machines each passed the 15 native tests. All six pilot result files agreed byte for byte across the machines. The second validation report matched verification.json exactly. The 256³ calculation ran on one machine. Docker was unavailable to the test account, so container execution, other host platforms and volunteer deployment remain unverified. A production image should use a reviewed immutable image digest. Exact replay costs one additional local calculation per job. A pilot would need to assess reproducibility and a more efficient validation policy before volunteer computing offers net benefit. See the [BOINC Central eligibility and publication requirements](https://boinc.berkeley.edu/central/scientist.php). This package does not create accounts, upload files or submit work.

## Small NVIDIA cross-check

An independent CUDA implementation uses six bond projectors, Jacobi rotations and one thread per reciprocal point. It checks the 8³ zero-shear case only. Compiler Explorer returned the nine values in gpu.json on a Tesla T4. The checked outputs are the mean trace, mean trace of the squared matrix, zero-point term and six heat capacities. gpu-check.json compares them with the Python result. This establishes agreement on a small fixed input. There is no speed measurement or reserved GPU allocation.

Run the first command from this directory to check the saved numbers offline. To obtain new numbers on a CUDA host, select the architecture for that GPU. The example selects a T4. The CPU campaign and Docker worker do not require CUDA.

```sh
python3 -B verify_gpu.py
nvcc -O2 -arch=sm_75 pilot.cu -o fcc-test
./fcc-test > cuda-output.txt
python3 -B verify_gpu.py cuda-output.txt
```
