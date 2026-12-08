"""3d cc finite vol. spatial solver intaking grid.py and calling mats.py

solves the 2/3d steady state spatial neutron diffusion eigenvalue problem
"""

from grid import Grid
from mats import M
import numpy as np
import scipy.sparse as ss


class Sptl:
    def __init__(self, grid: Grid):
        self.grid = grid
        self.N = grid.N
        self.h = 100 * grid.h
        self.V = np.prod(self.h)
        self.G = len(M[0].a)  # 2

        # original indices where active cells are
        self.activeIDX = np.where(self.grid.mat >= 0)[0]
        self.coords = self.grid.map[self.activeIDX]
        # index of actualcompressed 3d map

        # LOOPING ARRAY MAIN: gives material of each cell of interest
        self.active = self.grid.mat[self.activeIDX]  # row i is active[i]

    def matCoef(self):
        """build vectors of material values for easy access"""
        n = len(self.active)  # total num cells

        self.D = np.zeros((n, 2))  # all these are [cell, group]
        self.rem = np.zeros((n, 2))
        self.s = np.zeros((n, 2, 2))  # cell, from, to
        self.f = np.zeros((n, 2))
        self.chi = np.zeros((n, 2))

        for matID, material in M.items():
            # example 0, fuel so i can pull fuel props from 0 in th emat array
            mask = self.active == matID  # mask where matID is fuel
            self.D[mask] = material.D
            # if we are on 0 for fuel, all the fuel cells will get fuel.D, etc
            self.rem[mask] = material.rem
            self.s[mask] = material.s
            self.f[mask] = material.f
            self.chi[mask] = material.chi

    def build(self, alfa=0):
        """build the loss and gain matrices without delayed neutrons"""
        self.matCoef()

        Nx = self.N[0]
        if len(self.N) == 3:
            strides = np.array(
                [
                    1,
                    -1,
                    Nx * self.N[2],
                    -Nx * self.N[2],
                    Nx,
                    -Nx,
                ]
            ).astype(int)
        # length to x nbr, y nbr, z nbr
        else:
            strides = np.array([1, -1, Nx, -Nx]).astype(int)

        nbrIDX = self.activeIDX[:, None] + strides[None, :]  # [cell, nbridx]
        # gives real index for each nbr for each cell
        nbr = self.grid.mat[nbrIDX]  # retrieve material of each nbr, for each cell
        # print(nbr)
        # print(nbrIDX)
        interior = nbr >= 0  # where real cells are
        bdry = nbr == -1  # where air

        hdir = np.repeat(self.h, 2)
        Area = self.V / hdir
        # returns area based on which face direction you are lookings

        Bs = []  # B matrix for each group
        Ss = [[None for k in range(self.G)] for l in range(self.G)]
        # i want to make this generalized instead of hardcoding it.o
        # only 0,1 and 1,0 are used in a 2 group case and theres no upscatter
        # so really only 1,0 here
        Fs = [[None for k in range(self.G)] for l in range(self.G)]

        ##################################### BUILDING B
        for g in range(self.G):
            rows, cols, vals = [], [], []

            i, d = np.where(interior)
            # returns row, nbr directions that are interiors. if i=[0] d=[1] there is interior on the -x face
            j = np.searchsorted(self.activeIDX, nbrIDX[i, d])
            # nbrIDX[i,d] is real index of face d of cell i. searchsorted finds the matrix index where
            # that real nbr index fits into the real index.
            Di = self.D[i, g]
            Dj = self.D[j, g]  # nbr D
            Df = 2 * Di * Dj / (Di + Dj)  # harmonic

            fancyD = Df * Area[d] / hdir[d]

            # bdry
            ib, db = np.where(bdry)
            # ib is the bdry cell and db is the bdry direction. db used just for geometry
            h = hdir[db]

            bc = self.D[ib, g] * Area[db] / (h / 2 + alfa * self.D[ib, g])
            # given robin bc substituting for D

            rows = np.concatenate((i, i, ib))
            cols = np.concatenate((j, i, ib))
            vals = np.concatenate((-fancyD, fancyD, bc))
            # this is a way to design sparse matrices by defining column and row values.
            # so at all the i,j slots, the negative fancy D will go in that slot. There are six of these per row i
            # on the diagonals the positives are placed, B_ii = fancy D and on boundary diagonal values the BC goes in.

            # REMOVAL ###
            m = np.arange(len(self.active))
            # just make a list of every row/col
            rows = np.concatenate((rows, m))
            cols = np.concatenate((cols, m))
            vals = np.concatenate((vals, self.V * self.rem[:, g]))
            # just go down the line with precalcualted removals

            B = ss.coo_matrix(
                (vals, (rows, cols)), shape=(len(self.active), len(self.active))
            ).tocsr()
            # this is how coordinate sparse matrix is build. specify values, their locations, and shape of real matrix
            Bs.append(B)
            ######################################################
            ### SCATTERING and FISSION

            for h in range(self.G):  # swap out if too slow
                Ss[g][h] = ss.diags(
                    self.V * self.s[:, h, g]
                ).tocsr()  # s is [cell, from, to]
                # and g is to, row landing in
                # i dont think i have to deal with h==g because they are set to zero in mats.py
            for h in range(self.G):
                Fs[g][h] = ss.diags(self.chi[:, g] * self.V * self.f[:, h]).tocsr()
                # Fs[g][h] means row g col h. row g is the neutron source, so chi is for g.
                # col h is the fissioned group, the source of the fission, multiplied by flux h so its a column

        # print([b.toarray() for b in Bs])
        B = ss.block_diag(Bs, format="csr")
        # print(B.toarray())
        S = ss.bmat(Ss, format="csr")
        self.F = ss.bmat(Fs, format="csr")
        self.L = B - S

        # for name in ("F", "L"):
        #     A = getattr(self, name)
        #     memory = A.data.nbytes + A.indices.nbytes + A.indptr.nbytes

        #     print(f"{name}: {memory / 1024**2:.3f} MB")

    def keig(self, tol=1e-10, maxit=10_000):
        
        """L0= 1/k F0
        L0^w+1 = 1/k F0^w
        solves k eigenvalue problem via power iteration. currently uses LU factoring"""
        L = self.L
        F = self.F

        # kL phi = F phi
        # k phi = L^-1 F phi = M phi

        # solving with GS:
        # LO = ss.tril(L, format="csr")
        # U = ss.triu(L, k=1, format="csr")
        lu = ss.linalg.splu(L.tocsc())

        fi = np.ones(self.L.shape[0])  # initial guess flat
        fi /= np.linalg.norm(fi)  # len 1

        k = 1  # initial guess
        for kit in range(maxit):

            b = F @ fi
            x = fi.copy()
            # now Lphi = b
            # or LO phi_new = b - U@phi_old

            x = lu.solve(b)

            knew = np.linalg.norm(x)  # technically div by old phi but it is 1
            finew = x / knew

            # if kit % 100 == 0:
            #     print(f"ITER: {kit}")
            #     print(f"K: {knew},    k Diff: {knew-k}")
            #     print(f"PHI DIFF: {np.linalg.norm(finew-fi)}")
            if abs(knew - k) / knew <= tol and np.linalg.norm(finew - fi) <= tol:
                # print(f"OUTERS= {kit}")
                self.k, self.phi = knew, finew
                return knew, finew
            k, fi = knew, finew
        raise RuntimeError("k EIGENVALUE POWER DID NOT CONVERGE")

    def export(self, phi, filename="flux.vti"):
        """export flux results to vti/vtks"""
        import pyvista as pv

        Nx, Ny, Nz = map(int, self.N)
        n = len(self.active)

        img = pv.ImageData(
            dimensions=(Nx + 1, Ny + 1, Nz + 1),
            spacing=tuple(self.grid.h),
            origin=(0, 0, 0),
        )

        # Convert your x,z,y ordering into VTK's x,y,z ordering
        def vtk_order(arr):
            return arr.reshape(Ny, Nz, Nx).transpose(2, 0, 1).ravel(order="F")

        # Material IDs, including -1 air cells
        img.cell_data["Material"] = vtk_order(self.grid.mat)

        # Restore each energy group's compressed flux
        for g in range(self.G):
            full = np.full(len(self.grid.mat), np.nan)
            full[self.activeIDX] = phi[g * n : (g + 1) * n]

            img.cell_data[f"Flux Group {g + 1}"] = vtk_order(full)

        img.save("visuals/pv/" + filename)
        print("VTK saved")

    def moveRod(self, x: int, z: int,pctIn,alfa=0):
        """x and z are which block's rod you want to move"""
        x, z = x + 0.4, z + 0.4
        xclose = np.isclose(self.coords[:, 0], x)
        zclose = np.isclose(self.coords[:, 2], z)
        idxs=np.where(xclose&zclose)[0]
        #finds where both x and z are the location of interest

        idxs=idxs[np.argsort(self.coords[idxs,1])[::-1]]
        idxs=idxs[np.isin(self.active[idxs],[0,1])]
        #ensures the indices of interest are fuel
        #sorts from highest to lowest

        #find number of cells to insert rod based on pctIn
        n=int(np.floor(len(idxs)*np.clip(pctIn,0,100)/100+.5))
        #clip just protects against misinput
        #basically just (0.pctIn * 3) if 3 cells tall, add .5 and floor
        self.active[idxs[:n]]=1
        self.active[idxs[n:]]=0
        self.grid.mat[self.activeIDX[idxs]]=self.active[idxs]
        #send new data back to grid shape
        self.build(alfa)

