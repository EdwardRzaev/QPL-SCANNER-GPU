/* ============================================================================
 * qpl_gpu_scan.c - exhaustive search for linear QPL(3,e) codes via lattice
 * enumeration (OpenCL).
 *
 * Theory:
 *   A linear QPL(3,e) code exists iff a sublattice L of Z^3 exists with
 *     (A) lambda_1(L) >= 2e+1 in the l1 metric,
 *     (B) det L = N in [max(|S_e|, ceil(19(2e+1)^3/108)), |S_{e+1}|-1],
 *     (C) discrete l1 covering radius of L <= e+1.
 *   Any such L has a basis (v1,v2,v3), sorted by l1 norm, with
 *   ||v1||, ||v2|| in [2e+1, 2e+3] and ||v3|| in [2e+1, 3e+4]
 *   (covering => lambda_3 <= 2e+3; Mahler-Weyl => ||v3|| <= 1.5 lambda_3).
 *
 * Pipeline per shell e:
 *   host  : shell vectors of norm 2e+1..2e+3; FD = fundamental domain of B3
 *           (v1); V+ = sign-normalized half (v2), sorted by norm
 *   GPU A : pair sieve  - norm order, Sidon ||v1 +- v2|| >= 2e+1,
 *           slab reachability ||v1 x v2||_inf * (3e+4) >= NLO;
 *           surviving pairs bucketed by ||v2||
 *   GPU B : per pair, v3 enumerated directly in the slab
 *           NLO <= (v1 x v2).v3 <= NHI, ||v2|| <= ||v3|| <= 3e+4
 *           -> triple Sidon (8 checks) -> exact lambda_1 via coefficient
 *           enumeration |c_i| <= CMAX (Cramer)
 *   host  : drain candidates per bucket, dedupe by HNF (hash set),
 *           independent recheck (det, lambda_1), covering-radius BFS on
 *           Z^3/L, Smith invariants -> report codes
 *
 * Build (MSYS2 UCRT64):  gcc -O3 -fopenmp -o qpl_gpu_scan.exe qpl_gpu_scan.c -lOpenCL
 * Build (Linux):         gcc -O3 -fopenmp -o qpl_gpu_scan qpl_gpu_scan.c -lOpenCL
 *
 * Usage:  qpl_gpu_scan <emin> <emax> [--device N] [--block N]
 *   positive control:  qpl_gpu_scan 1 7   (must find N=421,422,426,438,455
 *                                          at e=6 and N=635 at e=7)
 *   main run:          qpl_gpu_scan 8 54
 * ==========================================================================*/
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NBKT 3      /* buckets by ||v2|| in [2e+1, 2e+3] */

/* ------------------------------------------------------------------ kernel */
static const char *KSRC =
"__kernel void pair_sieve(\n"
"    __global const int4 *fd, int fd0, int fdCnt,\n"
"    __global const int4 *vp, int nvp,\n"
"    int MLO, int MV3, int NLO,\n"
"    __global int *bktCnt, __global int8 *bktBuf, int cap)\n"
"{\n"
"    long gid = get_global_id(0);\n"
"    if (gid >= (long)fdCnt * nvp) return;\n"
"    int j  = (int)(gid % nvp);\n"
"    int bi = (int)(gid / nvp);\n"
"    int4 a = fd[fd0 + bi];\n"
"    int4 b = vp[j];\n"
"    if (b.w < a.w) return;                                /* norm order   */\n"
"    if (abs(a.x+b.x)+abs(a.y+b.y)+abs(a.z+b.z) < MLO) return;  /* Sidon + */\n"
"    if (abs(a.x-b.x)+abs(a.y-b.y)+abs(a.z-b.z) < MLO) return;  /* Sidon - */\n"
"    int nx = a.y*b.z - a.z*b.y;\n"
"    int ny = a.z*b.x - a.x*b.z;\n"
"    int nz = a.x*b.y - a.y*b.x;\n"
"    int nmax = max(abs(nx), max(abs(ny), abs(nz)));\n"
"    if ((long)nmax * MV3 < NLO) return;   /* slab unreachable (l1-linf)  */\n"
"    int bkt = b.w - MLO;                  /* 0..2 by ||v2||              */\n"
"    int idx = atomic_inc(&bktCnt[bkt]);\n"
"    if (idx < cap) {\n"
"        int8 r = (int8)(a.x,a.y,a.z, b.x,b.y,b.z, b.w,0);\n"
"        bktBuf[(long)bkt*cap + idx] = r;\n"
"    }\n"
"}\n"
"\n"
"int fdivp(int a, int b) { int q = a / b; if (a % b != 0 && a < 0) q--; return q; } /* b>0 */\n"
"\n"
"__kernel void slab_scan(\n"
"    __global const int8 *pairs, int pbase, int npairs,\n"
"    int MLO, int MV3, int NLO, int NHI, int CMAX,\n"
"    __global int *cnts,                    /* [0]=slab [1]=sidon [2]=l1  */\n"
"    __global int *outCnt, __global int16 *out, int outCap)\n"
"{\n"
"    int gid = get_global_id(0);\n"
"    if (gid >= npairs) return;\n"
"    int8 P = pairs[pbase + gid];\n"
"    int ax=P.s0, ay=P.s1, az=P.s2, bx=P.s3, by=P.s4, bz=P.s5, bn=P.s6;\n"
"    int n[3];\n"
"    n[0] = ay*bz - az*by;\n"
"    n[1] = az*bx - ax*bz;\n"
"    n[2] = ax*by - ay*bx;\n"
"    int k = 0;\n"
"    if (abs(n[1]) > abs(n[k])) k = 1;\n"
"    if (abs(n[2]) > abs(n[k])) k = 2;\n"
"    int i1 = (k+1)%3, i2 = (k+2)%3;\n"
"    int nk = n[k], n1 = n[i1], n2 = n[i2];\n"
"    int sg = nk > 0 ? 1 : -1, m = abs(nk);\n"
"    int c_slab=0, c_sid=0, c_l1=0;\n"
"    for (int p = -MV3; p <= MV3; p++) {\n"
"      int r1 = MV3 - abs(p);\n"
"      for (int q = -r1; q <= r1; q++) {\n"
"        int r2 = r1 - abs(q);\n"
"        int base = n1*p + n2*q;\n"
"        /* nk*t + base in [NLO,NHI]  <=>  m*t in [lo,hi] */\n"
"        int lo = sg > 0 ? NLO - base : base - NHI;\n"
"        int hi = sg > 0 ? NHI - base : base - NLO;\n"
"        int tlo = -fdivp(-lo, m), thi = fdivp(hi, m);\n"
"        if (tlo < -r2) tlo = -r2;\n"
"        if (thi >  r2) thi =  r2;\n"
"        for (int t = tlo; t <= thi; t++) {\n"
"          int v[3]; v[k] = t; v[i1] = p; v[i2] = q;\n"
"          int cx = v[0], cy = v[1], cz = v[2];\n"
"          int cn = abs(cx)+abs(cy)+abs(cz);\n"
"          if (cn < bn) continue;                         /* sorted basis */\n"
"          int d = nk*t + base;                           /* = det > 0    */\n"
"          c_slab++;\n"
"          if (abs(cx+ax)+abs(cy+ay)+abs(cz+az) < MLO) continue;\n"
"          if (abs(cx-ax)+abs(cy-ay)+abs(cz-az) < MLO) continue;\n"
"          if (abs(cx+bx)+abs(cy+by)+abs(cz+bz) < MLO) continue;\n"
"          if (abs(cx-bx)+abs(cy-by)+abs(cz-bz) < MLO) continue;\n"
"          if (abs(cx+ax+bx)+abs(cy+ay+by)+abs(cz+az+bz) < MLO) continue;\n"
"          if (abs(cx+ax-bx)+abs(cy+ay-by)+abs(cz+az-bz) < MLO) continue;\n"
"          if (abs(cx-ax+bx)+abs(cy-ay+by)+abs(cz-az+bz) < MLO) continue;\n"
"          if (abs(cx-ax-bx)+abs(cy-ay-by)+abs(cz-az-bz) < MLO) continue;\n"
"          c_sid++;\n"
"          int ok = 1;                    /* exact lambda_1 >= MLO        */\n"
"          for (int c1 = 0; c1 <= CMAX && ok; c1++)\n"
"          for (int c2 = (c1 ? -CMAX : 0); c2 <= CMAX && ok; c2++)\n"
"          for (int c3 = ((c1|c2) ? -CMAX : 1); c3 <= CMAX && ok; c3++) {\n"
"              int vx = c1*ax + c2*bx + c3*cx;\n"
"              int vy = c1*ay + c2*by + c3*cy;\n"
"              int vz = c1*az + c2*bz + c3*cz;\n"
"              if (abs(vx)+abs(vy)+abs(vz) < MLO) ok = 0;\n"
"          }\n"
"          if (!ok) continue;\n"
"          c_l1++;\n"
"          int o = atomic_inc(outCnt);\n"
"          if (o < outCap)\n"
"              out[o] = (int16)(ax,ay,az, bx,by,bz, cx,cy,cz, d,\n"
"                               0,0,0,0,0,0);\n"
"        }\n"
"      }\n"
"    }\n"
"    if (c_slab) atomic_add(&cnts[0], c_slab);\n"
"    if (c_sid)  atomic_add(&cnts[1], c_sid);\n"
"    if (c_l1)   atomic_add(&cnts[2], c_l1);\n"
"}\n";

/* ------------------------------------------------------------- host utils */
typedef struct { int x, y, z, n; } V4;

static long long Ssz(long long e) {                 /* |S_{3,e}| */
    return (4*e*e*e + 6*e*e + 8*e + 3) / 3;
}
static long long cutoff(long long e) {              /* ceil(19(2e+1)^3/108) */
    long long t = 2*e + 1;
    return (19*t*t*t + 107) / 108;
}
static int cmp_norm(const void *A, const void *B) {
    const V4 *a = A, *b = B;
    if (a->n != b->n) return a->n - b->n;
    if (a->x != b->x) return a->x - b->x;
    if (a->y != b->y) return a->y - b->y;
    return a->z - b->z;
}
static long long gcdll(long long a, long long b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b) { long long t = a % b; a = b; b = t; }
    return a;
}
static long long fdivq(long long a, long long b) {  /* floor division, b>0 */
    long long q = a / b, r = a % b;
    return (r < 0) ? q - 1 : q;
}

/* HNF: columns of M generate the lattice; lower triangular, positive diag */
static void hnf3(long long M[3][3]) {
    for (int r = 0; r < 3; r++) {
        for (;;) {
            int jm = -1; long long best = 0;
            for (int j = r; j < 3; j++) {
                long long v = M[r][j] < 0 ? -M[r][j] : M[r][j];
                if (v && (jm < 0 || v < best)) { jm = j; best = v; }
            }
            if (jm < 0) return;
            if (jm != r)
                for (int i = 0; i < 3; i++) {
                    long long t = M[i][r]; M[i][r] = M[i][jm]; M[i][jm] = t;
                }
            int done = 1;
            for (int j = r + 1; j < 3; j++) {
                if (M[r][j]) {
                    long long qq = M[r][j] / M[r][r];
                    for (int i = 0; i < 3; i++) M[i][j] -= qq * M[i][r];
                    if (M[r][j]) done = 0;
                }
            }
            if (done) break;
        }
        if (M[r][r] < 0)
            for (int i = 0; i < 3; i++) M[i][r] = -M[i][r];
    }
    long long qq;
    qq = fdivq(M[1][0], M[1][1]);
    M[1][0] -= qq*M[1][1]; M[2][0] -= qq*M[2][1];
    qq = fdivq(M[2][0], M[2][2]); M[2][0] -= qq*M[2][2];
    qq = fdivq(M[2][1], M[2][2]); M[2][1] -= qq*M[2][2];
}

/* Smith invariants d1|d2|d3 via gcds of minors */
static void smith3(long long M[3][3], long long N, long long d[3]) {
    long long g1 = 0, g2 = 0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) g1 = gcdll(g1, M[i][j]);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            int i1=(i+1)%3, i2=(i+2)%3, j1=(j+1)%3, j2=(j+2)%3;
            long long m = M[i1][j1]*M[i2][j2] - M[i1][j2]*M[i2][j1];
            g2 = gcdll(g2, m);
        }
    d[0] = g1; d[1] = g2 / g1; d[2] = N / g2;
}

/* BFS covering radius on Z^3/L, L given by lower-triangular HNF columns */
static int covering_radius(long long H[3][3], long long N) {
    long long h00=H[0][0], h10=H[1][0], h20=H[2][0];
    long long h11=H[1][1], h21=H[2][1], h22=H[2][2];
    int *dist = malloc((size_t)N * sizeof(int));
    int *qx = malloc((size_t)N*sizeof(int));
    int *qy = malloc((size_t)N*sizeof(int));
    int *qz = malloc((size_t)N*sizeof(int));
    if (!dist||!qx||!qy||!qz) { free(dist);free(qx);free(qy);free(qz); return -1; }
    for (long long i = 0; i < N; i++) dist[i] = -1;
    long long head = 0, tail = 0;
    dist[0] = 0; qx[0]=0; qy[0]=0; qz[0]=0; tail = 1;
    int maxd = 0;
    static const int mv[6][3] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    while (head < tail) {
        long long x = qx[head], y = qy[head], z = qz[head];
        long long idx0 = (x*h11 + y)*h22 + z;
        int dcur = dist[idx0];
        head++;
        for (int m = 0; m < 6; m++) {
            long long nx = x+mv[m][0], ny = y+mv[m][1], nz = z+mv[m][2], qq;
            qq = fdivq(nx, h00); nx -= qq*h00; ny -= qq*h10; nz -= qq*h20;
            qq = fdivq(ny, h11); ny -= qq*h11; nz -= qq*h21;
            qq = fdivq(nz, h22); nz -= qq*h22;
            long long idx = (nx*h11 + ny)*h22 + nz;
            if (dist[idx] < 0) {
                dist[idx] = dcur + 1;
                if (dcur + 1 > maxd) maxd = dcur + 1;
                qx[tail]=(int)nx; qy[tail]=(int)ny; qz[tail]=(int)nz; tail++;
            }
        }
    }
    if (tail != N) maxd = 1 << 29;         /* disconnected: impossible */
    free(dist); free(qx); free(qy); free(qz);
    return maxd;
}

/* exact lambda_1 on host (independent recheck) */
static int host_lambda1(const int v[3][3], int cm) {
    int best = 1 << 29;
    for (int c1 = 0; c1 <= cm; c1++)
    for (int c2 = (c1 ? -cm : 0); c2 <= cm; c2++)
    for (int c3 = ((c1|c2) ? -cm : 1); c3 <= cm; c3++) {
        int x = c1*v[0][0] + c2*v[1][0] + c3*v[2][0];
        int y = c1*v[0][1] + c2*v[1][1] + c3*v[2][1];
        int z = c1*v[0][2] + c2*v[1][2] + c3*v[2][2];
        int n = abs(x)+abs(y)+abs(z);
        if (n < best) best = n;
    }
    return best;
}

/* ------------------------------------- hash set of HNF keys + basis store */
typedef struct { long long k[6]; int v[3][3]; } Rec;
static Rec *uniq = NULL; static int nuniq = 0, capuniq = 0;
static int *htab = NULL;  static int htcap = 0;      /* stores idx+1 */

static unsigned long long keyhash(const long long *k) {
    unsigned long long h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 6; i++) {
        h ^= (unsigned long long)k[i] + 0x9e3779b97f4a7c15ULL + (h<<6) + (h>>2);
        h *= 0xff51afd7ed558ccdULL;
    }
    return h;
}
static void ht_grow(void) {
    int nc = htcap ? htcap * 2 : (1 << 16);
    int *nt = calloc(nc, sizeof(int));
    for (int i = 0; i < htcap; i++)
        if (htab[i]) {
            unsigned long long h = keyhash(uniq[htab[i]-1].k);
            int p = (int)(h & (nc - 1));
            while (nt[p]) p = (p + 1) & (nc - 1);
            nt[p] = htab[i];
        }
    free(htab); htab = nt; htcap = nc;
}
static int ht_insert(const long long *k, const int v[3][3]) {
    if (nuniq * 10 >= htcap * 7) ht_grow();
    unsigned long long h = keyhash(k);
    int p = (int)(h & (htcap - 1));
    while (htab[p]) {
        if (!memcmp(uniq[htab[p]-1].k, k, 6*sizeof(long long))) return 0;
        p = (p + 1) & (htcap - 1);
    }
    if (nuniq == capuniq) {
        capuniq = capuniq ? capuniq * 2 : 4096;
        uniq = realloc(uniq, (size_t)capuniq * sizeof(Rec));
    }
    memcpy(uniq[nuniq].k, k, 6*sizeof(long long));
    memcpy(uniq[nuniq].v, v, sizeof(uniq[nuniq].v));
    htab[p] = ++nuniq;
    return 1;
}
static void ht_reset(void) {
    free(uniq); free(htab);
    uniq = NULL; htab = NULL; nuniq = 0; capuniq = 0; htcap = 0;
}

/* ------------------------------------------------------------- OpenCL glue */
#define CLCHK(st, msg) do { if ((st) != CL_SUCCESS) { \
    fprintf(stderr, "OpenCL error %d at %s\n", (int)(st), msg); exit(1); } } while (0)

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
            "usage: %s <emin> <emax> [--device N] [--block N]\n"
            "control run: %s 1 7    main run: %s 8 54\n",
            argv[0], argv[0], argv[0]);
        return 1;
    }
    int emin = atoi(argv[1]), emax = atoi(argv[2]);
    int devsel = 0, BLK0 = 16;
    for (int i = 3; i < argc - 1; i++) {
        if (!strcmp(argv[i], "--device")) devsel = atoi(argv[i+1]);
        if (!strcmp(argv[i], "--block"))  BLK0   = atoi(argv[i+1]);
    }
    if (emin < 1 || emax > 60 || emin > emax) { fprintf(stderr, "bad e range\n"); return 1; }

    cl_uint np = 0; clGetPlatformIDs(0, NULL, &np);
    if (!np) { fprintf(stderr, "no OpenCL platforms\n"); return 1; }
    cl_platform_id *plats = malloc(np * sizeof(*plats));
    clGetPlatformIDs(np, plats, NULL);
    cl_device_id devs[16]; int ndev = 0;
    for (cl_uint p = 0; p < np && ndev < 16; p++) {
        cl_uint nd = 0;
        clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &nd);
        if (nd > (cl_uint)(16 - ndev)) nd = 16 - ndev;
        if (nd) clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, nd, devs + ndev, NULL);
        ndev += nd;
    }
    for (int i = 0; i < ndev; i++) {
        char nm[256]; clGetDeviceInfo(devs[i], CL_DEVICE_NAME, sizeof nm, nm, NULL);
        fprintf(stderr, "%c device %d: %s\n", i == devsel ? '*' : ' ', i, nm);
    }
    if (devsel >= ndev) { fprintf(stderr, "no such device\n"); return 1; }
    cl_int st;
    cl_context ctx = clCreateContext(NULL, 1, &devs[devsel], NULL, NULL, &st);
    CLCHK(st, "context");
    cl_command_queue q = clCreateCommandQueue(ctx, devs[devsel], 0, &st);
    CLCHK(st, "queue");
    cl_program prog = clCreateProgramWithSource(ctx, 1, &KSRC, NULL, &st);
    CLCHK(st, "program");
    st = clBuildProgram(prog, 1, &devs[devsel], "-cl-std=CL1.2", NULL, NULL);
    if (st != CL_SUCCESS) {
        char log[65536]; size_t ll;
        clGetProgramBuildInfo(prog, devs[devsel], CL_PROGRAM_BUILD_LOG,
                              sizeof log, log, &ll);
        fprintf(stderr, "build log:\n%s\n", log); return 1;
    }
    cl_kernel kA = clCreateKernel(prog, "pair_sieve", &st); CLCHK(st, "kA");
    cl_kernel kB = clCreateKernel(prog, "slab_scan",  &st); CLCHK(st, "kB");

    const int OUTCAP = 1 << 21;                       /* 2M records, 128 MB */
    cl_int16 *recs = malloc((size_t)OUTCAP * sizeof(cl_int16));
    long long grand_codes = 0;

    for (int e = emin; e <= emax; e++) {
        time_t t0 = time(NULL);
        int MLO = 2*e + 1, MP = 2*e + 3, MV3 = 3*e + 4;   /* = floor(1.5(2e+3)) */
        long long Slo = Ssz(e), Shi = Ssz(e + 1);
        long long NLO = Slo > cutoff(e) ? Slo : cutoff(e);
        long long NHI = Shi - 1;
        if (NLO > NHI) {
            printf("e=%2d  N-window empty (density bound) | CODES=0\n", e);
            fflush(stdout);
            continue;
        }
        int CMAX = (int)(((long long)(MLO-1) * MP * MV3) / NLO);
        if (CMAX < 1) CMAX = 1;

        /* shell vectors (v1, v2) */
        long long capv = 0;
        for (int m = MLO; m <= MP; m++) capv += 4LL*m*m + 2;
        V4 *all = malloc(capv * sizeof(V4)); int nall = 0;
        for (int m = MLO; m <= MP; m++)
            for (int x = -m; x <= m; x++) {
                int rx = m - abs(x);
                for (int y = -rx; y <= rx; y++) {
                    int rz = rx - abs(y);
                    if (rz == 0) all[nall++] = (V4){x, y, 0, m};
                    else { all[nall++] = (V4){x, y, rz, m};
                           all[nall++] = (V4){x, y, -rz, m}; }
                }
            }
        V4 *vp = malloc(nall * sizeof(V4)); int nvp = 0;
        V4 *fd = malloc(nall * sizeof(V4)); int nfd = 0;
        for (int i = 0; i < nall; i++) {
            V4 v = all[i];
            if (v.x > 0 || (v.x == 0 && v.y > 0) || (v.x == 0 && v.y == 0 && v.z > 0))
                vp[nvp++] = v;
            if (v.x >= v.y && v.y >= v.z && v.z >= 0) fd[nfd++] = v;
        }
        free(all);
        qsort(vp, nvp, sizeof(V4), cmp_norm);
        int bktMax = 0;
        for (int b = 0; b < NBKT; b++) {
            int c = 0;
            for (int i = 0; i < nvp; i++) if (vp[i].n == MLO + b) c++;
            if (c > bktMax) bktMax = c;
        }
        int cap = BLK0 * bktMax + 1024;   /* worst case pairs per block/bucket */

        cl_int4 *h4 = malloc((size_t)(nvp > nfd ? nvp : nfd) * sizeof(cl_int4));
        for (int i = 0; i < nvp; i++)
            h4[i] = (cl_int4){{vp[i].x, vp[i].y, vp[i].z, vp[i].n}};
        cl_mem dVP = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    (size_t)nvp * sizeof(cl_int4), h4, &st);
        CLCHK(st, "dVP");
        for (int i = 0; i < nfd; i++)
            h4[i] = (cl_int4){{fd[i].x, fd[i].y, fd[i].z, fd[i].n}};
        cl_mem dFD = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    (size_t)nfd * sizeof(cl_int4), h4, &st);
        CLCHK(st, "dFD");
        free(h4);
        cl_mem dBktCnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, NBKT*sizeof(cl_int), NULL, &st);
        CLCHK(st, "dBktCnt");
        cl_mem dBktBuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                        NBKT*(size_t)cap*sizeof(cl_int8), NULL, &st);
        CLCHK(st, "dBktBuf");
        cl_mem dCnts = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 3*sizeof(cl_int), NULL, &st);
        CLCHK(st, "dCnts");
        cl_mem dOutCnt = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(cl_int), NULL, &st);
        CLCHK(st, "dOutCnt");
        cl_mem dOut = clCreateBuffer(ctx, CL_MEM_READ_WRITE,
                                     (size_t)OUTCAP*sizeof(cl_int16), NULL, &st);
        CLCHK(st, "dOut");

        int iMLO = MLO, iMV3 = MV3, iNLO = (int)NLO, iNHI = (int)NHI, iOUT = OUTCAP;
        clSetKernelArg(kA, 0, sizeof(cl_mem), &dFD);
        clSetKernelArg(kA, 3, sizeof(cl_mem), &dVP);
        clSetKernelArg(kA, 4, sizeof(int), &nvp);
        clSetKernelArg(kA, 5, sizeof(int), &iMLO);
        clSetKernelArg(kA, 6, sizeof(int), &iMV3);
        clSetKernelArg(kA, 7, sizeof(int), &iNLO);
        clSetKernelArg(kA, 8, sizeof(cl_mem), &dBktCnt);
        clSetKernelArg(kA, 9, sizeof(cl_mem), &dBktBuf);
        clSetKernelArg(kA,10, sizeof(int), &cap);
        clSetKernelArg(kB, 0, sizeof(cl_mem), &dBktBuf);
        clSetKernelArg(kB, 3, sizeof(int), &iMLO);
        clSetKernelArg(kB, 4, sizeof(int), &iMV3);
        clSetKernelArg(kB, 5, sizeof(int), &iNLO);
        clSetKernelArg(kB, 6, sizeof(int), &iNHI);
        clSetKernelArg(kB, 7, sizeof(int), &CMAX);
        clSetKernelArg(kB, 8, sizeof(cl_mem), &dCnts);
        clSetKernelArg(kB, 9, sizeof(cl_mem), &dOutCnt);
        clSetKernelArg(kB,10, sizeof(cl_mem), &dOut);
        clSetKernelArg(kB,11, sizeof(int), &iOUT);

        ht_reset();
        long long tot_pairs = 0, tot_slab = 0, tot_sid = 0, tot_l1 = 0;
        int zero = 0, z3[3] = {0,0,0}, overflow = 0;
        clEnqueueWriteBuffer(q, dOutCnt, CL_TRUE, 0, sizeof(int), &zero, 0, NULL, NULL);
        clEnqueueWriteBuffer(q, dCnts, CL_TRUE, 0, 3*sizeof(int), z3, 0, NULL, NULL);

        for (int fd0 = 0; fd0 < nfd && !overflow; fd0 += BLK0) {
            int fdCnt = nfd - fd0 < BLK0 ? nfd - fd0 : BLK0;
            int zb[NBKT] = {0};
            clEnqueueWriteBuffer(q, dBktCnt, CL_TRUE, 0, NBKT*sizeof(int), zb, 0, NULL, NULL);
            clSetKernelArg(kA, 1, sizeof(int), &fd0);
            clSetKernelArg(kA, 2, sizeof(int), &fdCnt);
            size_t gA = (size_t)fdCnt * nvp;
            st = clEnqueueNDRangeKernel(q, kA, 1, NULL, &gA, NULL, 0, NULL, NULL);
            CLCHK(st, "launch A");
            int bc[NBKT];
            clEnqueueReadBuffer(q, dBktCnt, CL_TRUE, 0, NBKT*sizeof(int), bc, 0, NULL, NULL);
            for (int b = 0; b < NBKT; b++) {
                if (bc[b] > cap) { fprintf(stderr,
                    "FATAL: bucket overflow e=%d, rerun with smaller --block\n", e);
                    return 1; }
                if (!bc[b]) continue;
                tot_pairs += bc[b];
                int pbase = b * cap;
                clSetKernelArg(kB, 1, sizeof(int), &pbase);
                clSetKernelArg(kB, 2, sizeof(int), &bc[b]);
                size_t gB = (size_t)bc[b];
                st = clEnqueueNDRangeKernel(q, kB, 1, NULL, &gB, NULL, 0, NULL, NULL);
                CLCHK(st, "launch B");
                int nout;
                clEnqueueReadBuffer(q, dOutCnt, CL_TRUE, 0, sizeof(int), &nout, 0, NULL, NULL);
                if (nout > OUTCAP) { overflow = 1; break; }
                if (nout) {
                    clEnqueueReadBuffer(q, dOut, CL_TRUE, 0,
                        (size_t)nout*sizeof(cl_int16), recs, 0, NULL, NULL);
                    clEnqueueWriteBuffer(q, dOutCnt, CL_TRUE, 0, sizeof(int),
                        &zero, 0, NULL, NULL);
                    for (int r = 0; r < nout; r++) {
                        int v[3][3] = {
                            { recs[r].s[0], recs[r].s[1], recs[r].s[2] },
                            { recs[r].s[3], recs[r].s[4], recs[r].s[5] },
                            { recs[r].s[6], recs[r].s[7], recs[r].s[8] } };
                        long long M[3][3];
                        for (int i = 0; i < 3; i++)
                            for (int j = 0; j < 3; j++) M[i][j] = v[j][i];
                        hnf3(M);
                        long long key[6] = { M[0][0], M[1][0], M[2][0],
                                             M[1][1], M[2][1], M[2][2] };
                        ht_insert(key, v);
                    }
                }
                int c3[3];
                clEnqueueReadBuffer(q, dCnts, CL_TRUE, 0, 3*sizeof(int), c3, 0, NULL, NULL);
                clEnqueueWriteBuffer(q, dCnts, CL_TRUE, 0, 3*sizeof(int), z3, 0, NULL, NULL);
                tot_slab += c3[0]; tot_sid += c3[1]; tot_l1 += c3[2];
            }
        }
        if (overflow) {
            fprintf(stderr, "FATAL: out overflow e=%d, rerun with smaller --block\n", e);
            return 1;
        }

        /* ---- verify unique lattices: recheck + covering BFS ---- */
        int ncodes = 0;
        #pragma omp parallel for schedule(dynamic,16) reduction(+:ncodes)
        for (int u = 0; u < nuniq; u++) {
            long long M[3][3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++) M[i][j] = uniq[u].v[j][i];
            long long det =
                M[0][0]*(M[1][1]*M[2][2]-M[1][2]*M[2][1])
              - M[0][1]*(M[1][0]*M[2][2]-M[1][2]*M[2][0])
              + M[0][2]*(M[1][0]*M[2][1]-M[1][1]*M[2][0]);
            long long N = det < 0 ? -det : det;
            if (N < NLO || N > NHI) continue;                    /* paranoia */
            int l1 = host_lambda1(uniq[u].v, CMAX + 2);
            if (l1 < MLO) continue;                              /* paranoia */
            hnf3(M);
            int cov = covering_radius(M, N);
            if (cov < 0) { fprintf(stderr, "OOM in BFS\n"); exit(1); }
            if (cov > e + 1) continue;
            ncodes++;
            long long d[3]; smith3(M, N, d);
            #pragma omp critical
            {
            printf("e=%d  CODE FOUND  N=%lld  lambda1=%d  covrad=%d  group=Z%lld",
                   e, N, l1, cov, d[2]);
            if (d[1] > 1) printf(" x Z%lld", d[1]);
            if (d[0] > 1) printf(" x Z%lld", d[0]);
            printf("  basis (%d,%d,%d) (%d,%d,%d) (%d,%d,%d)\n",
                   uniq[u].v[0][0],uniq[u].v[0][1],uniq[u].v[0][2],
                   uniq[u].v[1][0],uniq[u].v[1][1],uniq[u].v[1][2],
                   uniq[u].v[2][0],uniq[u].v[2][1],uniq[u].v[2][2]);
            fflush(stdout);
            }
        }
        grand_codes += ncodes;

        printf("e=%2d  N=[%lld,%lld] CMAX=%d | FD=%d V+=%d | pairs=%lld "
               "slab=%lld sidon=%lld l1=%lld uniq=%d CODES=%d | %llds\n",
               e, NLO, NHI, CMAX, nfd, nvp, tot_pairs,
               tot_slab, tot_sid, tot_l1, nuniq, ncodes,
               (long long)(time(NULL) - t0));
        fflush(stdout);

        clReleaseMemObject(dVP); clReleaseMemObject(dFD);
        clReleaseMemObject(dBktCnt); clReleaseMemObject(dBktBuf);
        clReleaseMemObject(dCnts); clReleaseMemObject(dOutCnt);
        clReleaseMemObject(dOut);
        free(vp); free(fd);
    }
    printf("== done: e=%d..%d, total codes found: %lld ==\n", emin, emax, grand_codes);
    return 0;
}
