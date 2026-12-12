/* Núcleo do autômato celular de estados contínuos (Gray-Scott).
 * Atualização síncrona, Euler explícito, grade LxL.
 * stencil: 0 = Moore (9 pontos, Laplaciano isotrópico), 1 = von Neumann (5 pontos)
 * bc:      0 = periódica (toroidal), 1 = fluxo nulo (Neumann)
 */
#include <stdlib.h>
#include <string.h>

void gs_advance(int L, int nsteps, double F, double k, double Du, double Dv,
                double dt, int stencil, int bc, double *u, double *v)
{
    size_t N = (size_t)L * (size_t)L;
    int *im = (int *)malloc(L * sizeof(int));
    int *ip = (int *)malloc(L * sizeof(int));
    for (int i = 0; i < L; i++) {
        if (bc == 0) { im[i] = (i - 1 + L) % L; ip[i] = (i + 1) % L; }
        else         { im[i] = i > 0 ? i - 1 : 0; ip[i] = i < L - 1 ? i + 1 : L - 1; }
    }
    double *u2 = (double *)malloc(N * sizeof(double));
    double *v2 = (double *)malloc(N * sizeof(double));
    double *a = u, *b = v, *a2 = u2, *b2 = v2;
    double we, wd, wc;
    if (stencil == 0) { we = 2.0 / 3.0; wd = 1.0 / 6.0; wc = -10.0 / 3.0; }
    else              { we = 1.0;       wd = 0.0;       wc = -4.0; }
    const double fk = F + k;

    for (int s = 0; s < nsteps; s++) {
        for (int i = 0; i < L; i++) {
            const double *ur = a + (size_t)i * L, *um = a + (size_t)im[i] * L, *up = a + (size_t)ip[i] * L;
            const double *vr = b + (size_t)i * L, *vm = b + (size_t)im[i] * L, *vp = b + (size_t)ip[i] * L;
            double *uo = a2 + (size_t)i * L, *vo = b2 + (size_t)i * L;
            for (int j = 0; j < L; j++) {
                int jm = im[j], jp = ip[j];
                double uc = ur[j], vc = vr[j];
                double lu = we * (um[j] + up[j] + ur[jm] + ur[jp])
                          + wd * (um[jm] + um[jp] + up[jm] + up[jp]) + wc * uc;
                double lv = we * (vm[j] + vp[j] + vr[jm] + vr[jp])
                          + wd * (vm[jm] + vm[jp] + vp[jm] + vp[jp]) + wc * vc;
                double uvv = uc * vc * vc;
                uo[j] = uc + dt * (Du * lu - uvv + F * (1.0 - uc));
                double vn = vc + dt * (Dv * lv + uvv - fk * vc);
                vo[j] = (vn < 1e-20) ? 0.0 : vn;   /* evita números subnormais (lentidão) na extinção */
            }
        }
        double *t;
        t = a; a = a2; a2 = t;
        t = b; b = b2; b2 = t;
    }
    if (a != u) {
        memcpy(u, a, N * sizeof(double));
        memcpy(v, b, N * sizeof(double));
    }
    free(u2); free(v2); free(im); free(ip);
}
