import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
import gmsh
os.makedirs("Figures_Python_Project3_CellCentered", exist_ok=True)          # Create output folder for all figures

# ==============================================================
# PROJECT 3 - CELL-CENTERED + VERTEX-CENTERED FVM COMPARISON
# Solves the same Laplace problem with TWO FVM formulations,
# plus FDM and FEM references, then compares all of them.
#  Methods included:
#    1a) FVM Q1 vertex-centered (median-dual, structured)
#    1b) FVM Q1 cell-centered  (cell = control volume, structured)  [NEW]
#    2a) FVM P1 vertex-centered (median-dual, unstructured)
#    2b) FVM P1 cell-centered  (cell = control volume, unstructured) [NEW]
#    3 ) FDM 5-point polar
#    4 ) FEM Q1 structured (2x2 Gauss)
#    5 ) FEM P1 unstructured (3-point Gauss)
# ==============================================================

# ==============================================================
# Part 1a: Vertex-centered median-dual FVM with Q1 quadrilateral elements (STRUCTURED)
# ==============================================================

Mesh1 = [(81, 41), (161, 81), (321, 161)]                                   # (Nth, Nr) node grids for FVM Q1 vertex

errors1_v      = np.zeros(len(Mesh1))                                       # L2 error for each mesh (vertex)
delta_r1       = np.zeros(len(Mesh1))                                       # Radial spacing for each mesh
delta_theta1   = np.zeros(len(Mesh1))                                       # Angular spacing for each mesh

# Reference-coordinate midpoints of the 4 internal sub-CV segments (m_s -> centroid c)
xi_seg  = np.array([0.0,  0.5,  0.0, -0.5])
eta_seg = np.array([-0.5, 0.0,  0.5,  0.0])

for m, (Nth, Nr) in enumerate(Mesh1):
    th  = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    r   = np.linspace(1.0, 2.0, Nr)
    dth = 2.0*np.pi / Nth
    dr  = (2.0 - 1.0) / (Nr - 1)
    N   = Nth * Nr

    x_node = np.zeros(N)
    y_node = np.zeros(N)
    for i in range(Nth):
        for j in range(Nr):
            k = i*Nr + j
            x_node[k] = r[j] * np.cos(th[i])
            y_node[k] = r[j] * np.sin(th[i])

    Ne  = Nth * (Nr - 1)
    nec = np.zeros((Ne, 4), dtype=int)
    e = 0
    for i in range(Nth):
        if i + 1 == Nth:
            i_next = 0
        else:
            i_next = i + 1
        for j in range(Nr - 1):
            nec[e, 0] = i*Nr + j
            nec[e, 1] = i_next*Nr + j
            nec[e, 2] = i_next*Nr + (j+1)
            nec[e, 3] = i*Nr + (j+1)
            e += 1

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for e in range(Ne):
        nodes = nec[e]
        xe = x_node[nodes]
        ye = y_node[nodes]
        cx = 0.25*(xe[0] + xe[1] + xe[2] + xe[3])
        cy = 0.25*(ye[0] + ye[1] + ye[2] + ye[3])
        mx = np.zeros(4); my = np.zeros(4)
        mx[0] = 0.5*(xe[0] + xe[1]); my[0] = 0.5*(ye[0] + ye[1])
        mx[1] = 0.5*(xe[1] + xe[2]); my[1] = 0.5*(ye[1] + ye[2])
        mx[2] = 0.5*(xe[2] + xe[3]); my[2] = 0.5*(ye[2] + ye[3])
        mx[3] = 0.5*(xe[3] + xe[0]); my[3] = 0.5*(ye[3] + ye[0])

        for s in range(4):
            xi  = xi_seg[s]
            eta = eta_seg[s]
            dN_dxi  = 0.25 * np.array([-(1-eta),  (1-eta), (1+eta), -(1+eta)])
            dN_deta = 0.25 * np.array([-(1-xi),  -(1+xi),  (1+xi),  (1-xi)])
            J11 = np.sum(dN_dxi  * xe); J12 = np.sum(dN_dxi  * ye)
            J21 = np.sum(dN_deta * xe); J22 = np.sum(dN_deta * ye)
            detJ = J11*J22 - J12*J21
            dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ
            dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ
            n_x =  (cy - my[s])
            n_y = -(cx - mx[s])
            v_left  = s
            v_right = (s + 1) % 4
            for a in range(4):
                flux_coeff = dN_dx[a]*n_x + dN_dy[a]*n_y
                row_list.append(nodes[v_left]);  col_list.append(nodes[a]); val_list.append( flux_coeff)
                row_list.append(nodes[v_right]); col_list.append(nodes[a]); val_list.append(-flux_coeff)

    dirichlet = np.zeros(N, dtype=bool)
    for i in range(Nth):
        k = i*Nr + 0
        dirichlet[k] = True
        b[k] = 0.0
        k = i*Nr + (Nr - 1)
        dirichlet[k] = True
        b[k] = 1.5 * np.sin(th[i])

    row_arr = np.array(row_list); col_arr = np.array(col_list); val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]; col_arr = col_arr[keep]; val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])
    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b).reshape(Nth, Nr)

    u_exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])

    errors1_v[m]    = np.linalg.norm(u - u_exact) / np.sqrt(N)
    delta_r1[m]     = dr
    delta_theta1[m] = dth

slope_r1_v  = np.polyfit(np.log(delta_r1),     np.log(errors1_v), 1)[0]
slope_th1_v = np.polyfit(np.log(delta_theta1), np.log(errors1_v), 1)[0]

# ==============================================================
# Part 1b: CELL-CENTERED FVM with Q1 quadrilateral cells (STRUCTURED)  [NEW]
# Unknowns at cell centroids of an annular polar mesh. Each cell IS a
# control volume; flux across each face is a centered difference between
# the two adjacent cell-center values, scaled by the polar face area.
# ==============================================================

Mesh1c = [(81, 41), (161, 81), (321, 161)]                                  # (Nth, Nr) CELL counts (not nodes)

errors1_c      = np.zeros(len(Mesh1c))
delta_r1c      = np.zeros(len(Mesh1c))
delta_theta1c  = np.zeros(len(Mesh1c))

for m, (Nth, Nr) in enumerate(Mesh1c):
    dth = 2.0*np.pi / Nth                                                   # Angular cell width (periodic in theta)
    dr  = (2.0 - 1.0) / Nr                                                  # Radial cell width

    th_c = np.zeros(Nth)                                                    # Cell-center theta values
    for i in range(Nth):
        th_c[i] = (i + 0.5) * dth
    r_c = np.zeros(Nr)                                                      # Cell-center radial values
    for j in range(Nr):
        r_c[j] = 1.0 + (j + 0.5) * dr

    N = Nth * Nr                                                            # Total number of cells (unknowns)
    row_list = []; col_list = []; val_list = []
    b = np.zeros(N)

    for i in range(Nth):
        for j in range(Nr):
            k = i*Nr + j                                                    # Map (i, j) cell to 1D index
            r_s_face = 1.0 + j*dr                                           # South face radius (inner side of cell)
            r_n_face = 1.0 + (j+1)*dr                                       # North face radius (outer side of cell)
            a_ew = np.log(r_n_face / r_s_face) / dth                        # Coefficient for east/west theta-face flux

            if i + 1 == Nth:
                i_east = 0
            else:
                i_east = i + 1
            if i - 1 == -1:
                i_west = Nth - 1
            else:
                i_west = i - 1
            k_e = i_east*Nr + j
            k_w = i_west*Nr + j

            if j == Nr - 1:                                                 # North face on outer boundary (r = 2)
                u_outer = 1.5 * np.sin(th_c[i])
                a_n = r_n_face * dth / (dr/2.0)                             # Half-cell distance from center to face
                row_list.append(k); col_list.append(k); val_list.append(-a_n)
                b[k] -= a_n * u_outer
            else:
                a_n = r_n_face * dth / dr
                k_n = i*Nr + (j+1)
                row_list += [k, k]; col_list += [k_n, k]; val_list += [a_n, -a_n]

            if j == 0:                                                      # South face on inner boundary (r = 1)
                u_inner = 0.0
                a_s = r_s_face * dth / (dr/2.0)
                row_list.append(k); col_list.append(k); val_list.append(-a_s)
                b[k] -= a_s * u_inner
            else:
                a_s = r_s_face * dth / dr
                k_s = i*Nr + (j-1)
                row_list += [k, k]; col_list += [k_s, k]; val_list += [a_s, -a_s]

            row_list += [k, k]; col_list += [k_e, k]; val_list += [a_ew, -a_ew]   # East face (periodic)
            row_list += [k, k]; col_list += [k_w, k]; val_list += [a_ew, -a_ew]   # West face (periodic)

    A  = sp.csc_matrix((val_list, (row_list, col_list)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b).reshape(Nth, Nr)

    u_exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r_c[j] - 1.0/r_c[j]) * np.sin(th_c[i])         # Exact at cell centers

    errors1_c[m]     = np.linalg.norm(u - u_exact) / np.sqrt(N)
    delta_r1c[m]     = dr
    delta_theta1c[m] = dth

slope_r1_c  = np.polyfit(np.log(delta_r1c),     np.log(errors1_c), 1)[0]
slope_th1_c = np.polyfit(np.log(delta_theta1c), np.log(errors1_c), 1)[0]

# ==============================================================
# Part 2a: Vertex-centered median-dual FVM with P1 triangular elements (UNSTRUCTURED, GMSH)
# ==============================================================

target_h = [0.057, 0.028, 0.014]

errors2_v    = np.zeros(len(target_h))                                      # L2 error for each mesh (vertex)
h2           = np.zeros(len(target_h))                                      # Mean triangle edge length
N_nodes2     = np.zeros(len(target_h), dtype=int)
N_tri2       = np.zeros(len(target_h), dtype=int)
mesh_data2   = []                                                           # Cache (x_node, y_node, tri) for visualization
mesh_sol2_v  = []                                                           # Cache vertex-centered solutions
mesh_err2_v  = []                                                           # Cache vertex-centered errors

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)

for m, h_target in enumerate(target_h):
    gmsh.clear()
    gmsh.model.add("annulus_tri_" + str(m))
    outer = gmsh.model.occ.addDisk(0, 0, 0, 2.0, 2.0)
    inner = gmsh.model.occ.addDisk(0, 0, 0, 1.0, 1.0)
    gmsh.model.occ.cut([(2, outer)], [(2, inner)])
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h_target)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_target)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    node_coords = node_coords.reshape(-1, 3)
    N = len(node_tags)
    tag_to_idx = {}
    for i in range(N):
        tag_to_idx[int(node_tags[i])] = i
    x_node = node_coords[:, 0].copy()
    y_node = node_coords[:, 1].copy()

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2)
    tri_list = []
    for t, tags, nds in zip(elem_types, elem_tags, elem_node_tags):
        if t == 2:
            arr = np.array(nds, dtype=int).reshape(-1, 3)
            for row in arr:
                local_nodes = [tag_to_idx[int(tag)] for tag in row]
                tri_list.append(local_nodes)
    tri = np.array(tri_list, dtype=int)
    Ne = len(tri)

    row_list = []; col_list = []; val_list = []
    b = np.zeros(N)

    for e in range(Ne):
        nodes = tri[e]
        xe = x_node[nodes]; ye = y_node[nodes]
        AT2 = (xe[1]-xe[0])*(ye[2]-ye[0]) - (xe[2]-xe[0])*(ye[1]-ye[0])
        dN_dx = np.array([(ye[1]-ye[2]), (ye[2]-ye[0]), (ye[0]-ye[1])]) / AT2
        dN_dy = np.array([(xe[2]-xe[1]), (xe[0]-xe[2]), (xe[1]-xe[0])]) / AT2
        cx = (xe[0] + xe[1] + xe[2]) / 3.0
        cy = (ye[0] + ye[1] + ye[2]) / 3.0
        mx = np.zeros(3); my = np.zeros(3)
        mx[0] = 0.5*(xe[0] + xe[1]); my[0] = 0.5*(ye[0] + ye[1])
        mx[1] = 0.5*(xe[1] + xe[2]); my[1] = 0.5*(ye[1] + ye[2])
        mx[2] = 0.5*(xe[2] + xe[0]); my[2] = 0.5*(ye[2] + ye[0])

        for s in range(3):
            n_x =  (cy - my[s])
            n_y = -(cx - mx[s])
            v_left = s
            v_right = (s + 1) % 3
            for a in range(3):
                flux_coeff = dN_dx[a]*n_x + dN_dy[a]*n_y
                row_list.append(nodes[v_left]);  col_list.append(nodes[a]); val_list.append( flux_coeff)
                row_list.append(nodes[v_right]); col_list.append(nodes[a]); val_list.append(-flux_coeff)

    r_at_node  = np.sqrt(x_node**2 + y_node**2)
    th_at_node = np.arctan2(y_node, x_node)
    tol = 1e-6
    on_inner = np.abs(r_at_node - 1.0) < tol
    on_outer = np.abs(r_at_node - 2.0) < tol
    dirichlet = np.zeros(N, dtype=bool)
    for k in range(N):
        if on_inner[k]:
            dirichlet[k] = True; b[k] = 0.0
        elif on_outer[k]:
            dirichlet[k] = True; b[k] = 1.5 * np.sin(th_at_node[k])

    row_arr = np.array(row_list); col_arr = np.array(col_list); val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]; col_arr = col_arr[keep]; val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])
    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b)

    u_exact = (r_at_node - 1.0/r_at_node) * np.sin(th_at_node)
    errors2_v[m] = np.linalg.norm(u - u_exact) / np.sqrt(N)

    edge_lens = []
    for e in range(Ne):
        nds = tri[e]
        for (a, c) in [(0, 1), (1, 2), (2, 0)]:
            dx = x_node[nds[a]] - x_node[nds[c]]
            dy = y_node[nds[a]] - y_node[nds[c]]
            edge_lens.append(np.sqrt(dx*dx + dy*dy))
    h2[m]        = float(np.mean(edge_lens))
    N_nodes2[m]  = N
    N_tri2[m]    = Ne
    mesh_data2.append((x_node, y_node, tri))
    mesh_sol2_v.append(u.copy())
    mesh_err2_v.append(u - u_exact)

# Don't finalize gmsh yet - we'll reuse the same meshes for cell-centered below
slope_h2_v = np.polyfit(np.log(h2), np.log(errors2_v), 1)[0]

# ==============================================================
# Part 2b: CELL-CENTERED FVM with P1 triangular cells (UNSTRUCTURED)  [NEW]
# Unknowns at triangle centroids; each triangle IS a control volume.
# Two-point flux across each shared face uses the centroid-to-centroid
# distance and the face length. On boundary faces, distance from centroid
# to face midpoint with prescribed Dirichlet value.
# ==============================================================

errors2_c    = np.zeros(len(target_h))                                      # L2 error per mesh (cell-centered)
h2_c         = np.zeros(len(target_h))                                      # Mean triangle edge length (same triangles as vertex)
N_cells2_c   = np.zeros(len(target_h), dtype=int)                           # Number of cell unknowns = number of triangles
mesh_sol2_c  = []                                                           # Cache cell-centered solutions
mesh_err2_c  = []                                                           # Cache cell-centered errors
mesh_centroids_c = []                                                       # Cache centroids (for plotting)

for m in range(len(target_h)):
    x_node, y_node, tri = mesh_data2[m]                                     # Reuse the same gmsh triangle mesh
    Ne = len(tri)

    cx = np.zeros(Ne)                                                       # Triangle centroid x
    cy = np.zeros(Ne)                                                       # Triangle centroid y
    for e in range(Ne):
        nds = tri[e]
        cx[e] = (x_node[nds[0]] + x_node[nds[1]] + x_node[nds[2]]) / 3.0
        cy[e] = (y_node[nds[0]] + y_node[nds[1]] + y_node[nds[2]]) / 3.0

    edge_to_cells = {}                                                      # Map sorted edge (n1, n2) -> [cell list]
    for e in range(Ne):
        nds = tri[e]
        for (a, c) in [(0, 1), (1, 2), (2, 0)]:
            n1 = nds[a]; n2 = nds[c]
            if n1 < n2:
                key = (n1, n2)
            else:
                key = (n2, n1)
            if key in edge_to_cells:
                edge_to_cells[key].append(e)
            else:
                edge_to_cells[key] = [e]

    row_list = []; col_list = []; val_list = []
    b = np.zeros(Ne)

    for key, cells in edge_to_cells.items():
        n1, n2 = key
        x1 = x_node[n1]; y1 = y_node[n1]
        x2 = x_node[n2]; y2 = y_node[n2]
        edge_len = np.sqrt((x2-x1)**2 + (y2-y1)**2)
        xm = 0.5*(x1 + x2)
        ym = 0.5*(y1 + y2)

        if len(cells) == 2:                                                 # Interior face: shared by two triangles
            eP = cells[0]; eN = cells[1]
            dx = cx[eN] - cx[eP]
            dy = cy[eN] - cy[eP]
            d_PN = np.sqrt(dx*dx + dy*dy)
            coeff = edge_len / d_PN                                         # Two-point flux coefficient
            row_list += [eP, eP, eN, eN]
            col_list += [eN, eP, eP, eN]
            val_list += [coeff, -coeff, coeff, -coeff]
        else:                                                               # Boundary face: only one cell
            eP = cells[0]
            dx = xm - cx[eP]
            dy = ym - cy[eP]
            d_Pf = np.sqrt(dx*dx + dy*dy)
            coeff = edge_len / d_Pf
            r_face = np.sqrt(xm*xm + ym*ym)
            if r_face < 1.5:                                                # Inner boundary (r = 1)
                u_bc = 0.0
            else:                                                           # Outer boundary (r = 2)
                th_face = np.arctan2(ym, xm)
                u_bc = 1.5 * np.sin(th_face)
            row_list.append(eP); col_list.append(eP); val_list.append(-coeff)
            b[eP] -= coeff * u_bc

    A  = sp.csc_matrix((val_list, (row_list, col_list)), shape=(Ne, Ne))
    lu = spla.splu(A)
    u  = lu.solve(b)

    r_cell  = np.sqrt(cx*cx + cy*cy)
    th_cell = np.arctan2(cy, cx)
    u_exact = (r_cell - 1.0/r_cell) * np.sin(th_cell)

    errors2_c[m]   = np.linalg.norm(u - u_exact) / np.sqrt(Ne)
    h2_c[m]        = h2[m]                                                  # Same mesh, same h_mean
    N_cells2_c[m]  = Ne
    mesh_sol2_c.append(u.copy())
    mesh_err2_c.append(u - u_exact)
    mesh_centroids_c.append((cx.copy(), cy.copy()))

gmsh.finalize()

slope_h2_c = np.polyfit(np.log(h2_c), np.log(errors2_c), 1)[0]

# ==============================================================
# FDM 5-point central in polar coords (reference)
# ==============================================================

MeshFD = [(81, 41), (161, 81), (321, 161)]
errorsFD      = np.zeros(len(MeshFD))
delta_rFD     = np.zeros(len(MeshFD))
delta_thetaFD = np.zeros(len(MeshFD))

for m, (Nth, Nr) in enumerate(MeshFD):
    r   = np.linspace(1.0, 2.0, Nr)
    th  = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    d_r  = r[1] - r[0]
    d_th = th[1] - th[0]
    N    = Nth * Nr
    row_list = []; col_list = []; val_list = []
    b = np.zeros(N)
    for i in range(Nth):
        for j in range(Nr):
            k = i*Nr + j
            if j == 0:
                row_list += [k]; col_list += [k]; val_list += [1.0]; b[k] = 0.0
            elif j == Nr - 1:
                row_list += [k]; col_list += [k]; val_list += [1.0]; b[k] = 1.5 * np.sin(th[i])
            else:
                rj  = r[j]
                aN  = (rj + d_r/2) / (rj * d_r**2)
                aS  = (rj - d_r/2) / (rj * d_r**2)
                aEW = 1.0 / (rj**2 * d_th**2)
                aC  = -(aN + aS + 2*aEW)
                if i + 1 == Nth: i_right = 0
                else: i_right = i + 1
                if i - 1 == -1: i_left = Nth - 1
                else: i_left = i - 1
                row_list += [k, k, k, k, k]
                col_list += [i*Nr + j+1, i*Nr + j-1, i_right*Nr + j, i_left*Nr + j, k]
                val_list += [aN, aS, aEW, aEW, aC]
    A  = sp.csc_matrix((val_list, (row_list, col_list)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b).reshape(Nth, Nr)
    u_exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])
    errorsFD[m]      = np.linalg.norm(u - u_exact) / np.sqrt(N)
    delta_rFD[m]     = d_r
    delta_thetaFD[m] = d_th
slope_rFD  = np.polyfit(np.log(delta_rFD),     np.log(errorsFD), 1)[0]
slope_thFD = np.polyfit(np.log(delta_thetaFD), np.log(errorsFD), 1)[0]

# ==============================================================
# FEM Q1 structured (2x2 Gauss, reference)
# ==============================================================

MeshFE = [(81, 41), (161, 81), (321, 161)]
errorsFE = np.zeros(len(MeshFE))
delta_rFE = np.zeros(len(MeshFE))
delta_thetaFE = np.zeros(len(MeshFE))
gp_fe = np.array([-1.0/np.sqrt(3.0), 1.0/np.sqrt(3.0)])
gw_fe = np.array([1.0, 1.0])

for m, (Nth, Nr) in enumerate(MeshFE):
    th = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    r  = np.linspace(1.0, 2.0, Nr)
    dth = 2.0*np.pi / Nth
    dr  = (2.0 - 1.0) / (Nr - 1)
    N   = Nth * Nr
    x_node = np.zeros(N); y_node = np.zeros(N)
    for i in range(Nth):
        for j in range(Nr):
            k = i*Nr + j
            x_node[k] = r[j] * np.cos(th[i])
            y_node[k] = r[j] * np.sin(th[i])
    Ne  = Nth * (Nr - 1)
    nec = np.zeros((Ne, 4), dtype=int)
    e = 0
    for i in range(Nth):
        if i + 1 == Nth: i_next = 0
        else: i_next = i + 1
        for j in range(Nr - 1):
            nec[e, 0] = i*Nr + j
            nec[e, 1] = i_next*Nr + j
            nec[e, 2] = i_next*Nr + (j+1)
            nec[e, 3] = i*Nr + (j+1)
            e += 1
    row_list = []; col_list = []; val_list = []
    b = np.zeros(N)
    for e in range(Ne):
        nodes = nec[e]; xe = x_node[nodes]; ye = y_node[nodes]
        Ke = np.zeros((4, 4))
        for ig in range(2):
            for jg in range(2):
                xi = gp_fe[ig]; eta = gp_fe[jg]; wq = gw_fe[ig]*gw_fe[jg]
                dN_dxi  = 0.25 * np.array([-(1-eta),  (1-eta), (1+eta), -(1+eta)])
                dN_deta = 0.25 * np.array([-(1-xi),  -(1+xi),  (1+xi),  (1-xi)])
                J11 = np.sum(dN_dxi*xe); J12 = np.sum(dN_dxi*ye)
                J21 = np.sum(dN_deta*xe); J22 = np.sum(dN_deta*ye)
                detJ = J11*J22 - J12*J21
                dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ
                dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ
                Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * detJ * wq
        for a in range(4):
            for c in range(4):
                row_list.append(nodes[a]); col_list.append(nodes[c]); val_list.append(Ke[a, c])
    dirichlet = np.zeros(N, dtype=bool)
    for i in range(Nth):
        k = i*Nr + 0
        dirichlet[k] = True; b[k] = 0.0
        k = i*Nr + (Nr - 1)
        dirichlet[k] = True; b[k] = 1.5 * np.sin(th[i])
    row_arr = np.array(row_list); col_arr = np.array(col_list); val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]; col_arr = col_arr[keep]; val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])
    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A); u = lu.solve(b).reshape(Nth, Nr)
    u_exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])
    errorsFE[m]      = np.linalg.norm(u - u_exact) / np.sqrt(N)
    delta_rFE[m]     = dr
    delta_thetaFE[m] = dth
slope_rFE  = np.polyfit(np.log(delta_rFE), np.log(errorsFE), 1)[0]
slope_thFE = np.polyfit(np.log(delta_thetaFE), np.log(errorsFE), 1)[0]

# ==============================================================
# FEM P1 unstructured (3-point Gauss, reference)
# ==============================================================

errorsFE_P1 = np.zeros(len(target_h))
gw_tri = np.array([1.0/6.0, 1.0/6.0, 1.0/6.0])
for m in range(len(target_h)):
    x_node, y_node, tri = mesh_data2[m]
    N  = len(x_node); Ne = len(tri)
    row_list = []; col_list = []; val_list = []
    b = np.zeros(N)
    for e in range(Ne):
        nodes = tri[e]; xe = x_node[nodes]; ye = y_node[nodes]
        Ke = np.zeros((3, 3))
        dN_dxi_ref  = np.array([-1.0, 1.0, 0.0])
        dN_deta_ref = np.array([-1.0, 0.0, 1.0])
        J11 = xe[1]-xe[0]; J12 = ye[1]-ye[0]
        J21 = xe[2]-xe[0]; J22 = ye[2]-ye[0]
        detJ = J11*J22 - J12*J21
        dN_dx = ( J22*dN_dxi_ref - J12*dN_deta_ref) / detJ
        dN_dy = (-J21*dN_dxi_ref + J11*dN_deta_ref) / detJ
        for q in range(3):
            Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * abs(detJ) * gw_tri[q]
        for a in range(3):
            for c in range(3):
                row_list.append(nodes[a]); col_list.append(nodes[c]); val_list.append(Ke[a, c])
    r_at_node = np.sqrt(x_node**2 + y_node**2)
    th_at_node = np.arctan2(y_node, x_node)
    tol = 1e-6
    on_inner = np.abs(r_at_node - 1.0) < tol
    on_outer = np.abs(r_at_node - 2.0) < tol
    dirichlet = np.zeros(N, dtype=bool)
    for k in range(N):
        if on_inner[k]: dirichlet[k] = True; b[k] = 0.0
        elif on_outer[k]: dirichlet[k] = True; b[k] = 1.5 * np.sin(th_at_node[k])
    row_arr = np.array(row_list); col_arr = np.array(col_list); val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]; col_arr = col_arr[keep]; val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])
    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A); u = lu.solve(b)
    u_exact = (r_at_node - 1.0/r_at_node) * np.sin(th_at_node)
    errorsFE_P1[m] = np.linalg.norm(u - u_exact) / np.sqrt(N)
slope_h_FE_P1 = np.polyfit(np.log(h2), np.log(errorsFE_P1), 1)[0]

# ==============================================================
# Print tables
# ==============================================================

print("=== Table 1a: FVM Q1 VERTEX-centered (median-dual, structured) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh1)):
    mesh_str = f"{Mesh1[m][0]} x {Mesh1[m][1]}"
    if m == 0:
        rr, rt = "---", "---"
    else:
        rr = f"{np.log(errors1_v[m-1]/errors1_v[m])/np.log(delta_r1[m-1]/delta_r1[m]):.2f}"
        rt = f"{np.log(errors1_v[m-1]/errors1_v[m])/np.log(delta_theta1[m-1]/delta_theta1[m]):.2f}"
    print(f"{mesh_str:<15} {delta_r1[m]:<12.6f} {delta_theta1[m]:<12.6f} {errors1_v[m]:<12.4e} {rr:<10} {rt:<10}")
print(f"  Overall slope (dr) : {slope_r1_v:.2f}    (dtheta) : {slope_th1_v:.2f}")

print("\n=== Table 1b: FVM Q1 CELL-centered (cell = control volume, structured) ===")
print(f"{'Cells':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh1c)):
    mesh_str = f"{Mesh1c[m][0]} x {Mesh1c[m][1]}"
    if m == 0:
        rr, rt = "---", "---"
    else:
        rr = f"{np.log(errors1_c[m-1]/errors1_c[m])/np.log(delta_r1c[m-1]/delta_r1c[m]):.2f}"
        rt = f"{np.log(errors1_c[m-1]/errors1_c[m])/np.log(delta_theta1c[m-1]/delta_theta1c[m]):.2f}"
    print(f"{mesh_str:<15} {delta_r1c[m]:<12.6f} {delta_theta1c[m]:<12.6f} {errors1_c[m]:<12.4e} {rr:<10} {rt:<10}")
print(f"  Overall slope (dr) : {slope_r1_c:.2f}    (dtheta) : {slope_th1_c:.2f}")

print("\n=== Table 1c: Q1 VERTEX vs CELL head-to-head (structured polar mesh) ===")
print(f"{'Mesh':<15} {'dr':<12} {'Vertex error':<16} {'Cell error':<16} {'ratio (C/V)':<12}")
for m in range(len(Mesh1)):
    mesh_str = f"{Mesh1[m][0]} x {Mesh1[m][1]}"
    ratio = errors1_c[m] / errors1_v[m]
    print(f"{mesh_str:<15} {delta_r1[m]:<12.6f} {errors1_v[m]:<16.4e} {errors1_c[m]:<16.4e} {ratio:<12.3f}")
print(f"  Vertex slope (dr) : {slope_r1_v:.2f}    Cell slope (dr) : {slope_r1_c:.2f}")

print("\n=== Table 2a: FVM P1 VERTEX-centered (median-dual, unstructured) ===")
print(f"{'Nodes':<10} {'Triangles':<12} {'h_mean':<12} {'Error':<12} {'Rate_h':<10}")
for m in range(len(target_h)):
    if m == 0: rh = "---"
    else: rh = f"{np.log(errors2_v[m-1]/errors2_v[m])/np.log(h2[m-1]/h2[m]):.2f}"
    print(f"{N_nodes2[m]:<10} {N_tri2[m]:<12} {h2[m]:<12.6f} {errors2_v[m]:<12.4e} {rh:<10}")
print(f"  Overall slope (h) : {slope_h2_v:.2f}")

print("\n=== Table 2b: FVM P1 CELL-centered (cell = control volume, unstructured) ===")
print(f"{'Cells':<10} {'h_mean':<12} {'Error':<12} {'Rate_h':<10}")
for m in range(len(target_h)):
    if m == 0: rh = "---"
    else: rh = f"{np.log(errors2_c[m-1]/errors2_c[m])/np.log(h2_c[m-1]/h2_c[m]):.2f}"
    print(f"{N_cells2_c[m]:<10} {h2_c[m]:<12.6f} {errors2_c[m]:<12.4e} {rh:<10}")
print(f"  Overall slope (h) : {slope_h2_c:.2f}")

print("\n=== Table 2c: P1 VERTEX vs CELL head-to-head (unstructured triangle mesh) ===")
print(f"{'Index':<8} {'h_mean':<12} {'Vertex error':<16} {'Cell error':<16} {'ratio (C/V)':<12}")
for m in range(len(target_h)):
    ratio = errors2_c[m] / errors2_v[m]
    print(f"{m:<8} {h2[m]:<12.6f} {errors2_v[m]:<16.4e} {errors2_c[m]:<16.4e} {ratio:<12.3f}")
print(f"  Vertex slope (h) : {slope_h2_v:.2f}    Cell slope (h) : {slope_h2_c:.2f}")
print(f"  NOTE: cell-centered drops to ~1st-order because the centroid line is non-orthogonal to the face.")

print("\n=== Table 3: FDM 5-point polar (reference, structured) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(MeshFD)):
    mesh_str = f"{MeshFD[m][0]} x {MeshFD[m][1]}"
    if m == 0:
        rr, rt = "---", "---"
    else:
        rr = f"{np.log(errorsFD[m-1]/errorsFD[m])/np.log(delta_rFD[m-1]/delta_rFD[m]):.2f}"
        rt = f"{np.log(errorsFD[m-1]/errorsFD[m])/np.log(delta_thetaFD[m-1]/delta_thetaFD[m]):.2f}"
    print(f"{mesh_str:<15} {delta_rFD[m]:<12.6f} {delta_thetaFD[m]:<12.6f} {errorsFD[m]:<12.4e} {rr:<10} {rt:<10}")
print(f"  Overall slope (dr) : {slope_rFD:.2f}    (dtheta) : {slope_thFD:.2f}")

print("\n=== Table 4: FEM Q1 structured (2x2 Gauss, reference) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(MeshFE)):
    mesh_str = f"{MeshFE[m][0]} x {MeshFE[m][1]}"
    if m == 0:
        rr, rt = "---", "---"
    else:
        rr = f"{np.log(errorsFE[m-1]/errorsFE[m])/np.log(delta_rFE[m-1]/delta_rFE[m]):.2f}"
        rt = f"{np.log(errorsFE[m-1]/errorsFE[m])/np.log(delta_thetaFE[m-1]/delta_thetaFE[m]):.2f}"
    print(f"{mesh_str:<15} {delta_rFE[m]:<12.6f} {delta_thetaFE[m]:<12.6f} {errorsFE[m]:<12.4e} {rr:<10} {rt:<10}")
print(f"  Overall slope (dr) : {slope_rFE:.2f}    (dtheta) : {slope_thFE:.2f}")

print("\n=== Table 5: FEM P1 unstructured (3-point Gauss, reference) ===")
print(f"{'Nodes':<10} {'Triangles':<12} {'h_mean':<12} {'Error':<12} {'Rate_h':<10}")
for m in range(len(target_h)):
    if m == 0: rh = "---"
    else: rh = f"{np.log(errorsFE_P1[m-1]/errorsFE_P1[m])/np.log(h2[m-1]/h2[m]):.2f}"
    print(f"{N_nodes2[m]:<10} {N_tri2[m]:<12} {h2[m]:<12.6f} {errorsFE_P1[m]:<12.4e} {rh:<10}")
print(f"  Overall slope (h) : {slope_h_FE_P1:.2f}")

print("\n=== Table 6: Combined comparison (all seven methods) ===")
print(f"{'Mesh':<10} {'FVM Q1 V':<14} {'FVM Q1 C':<14} {'FVM P1 V':<14} {'FVM P1 C':<14} {'FDM':<14} {'FEM Q1':<14} {'FEM P1':<14}")
for m in range(len(Mesh1)):
    mesh_str = f"{Mesh1[m][0]}x{Mesh1[m][1]}"
    print(f"{mesh_str:<10} {errors1_v[m]:<14.4e} {errors1_c[m]:<14.4e} {errors2_v[m]:<14.4e} {errors2_c[m]:<14.4e} {errorsFD[m]:<14.4e} {errorsFE[m]:<14.4e} {errorsFE_P1[m]:<14.4e}")
print(f"{'Slope':<10} {slope_r1_v:<14.2f} {slope_r1_c:<14.2f} {slope_h2_v:<14.2f} {slope_h2_c:<14.2f} {slope_rFD:<14.2f} {slope_rFE:<14.2f} {slope_h_FE_P1:<14.2f}")

# ==============================================================
# Convergence plots
# ==============================================================

# Q1 vertex vs cell (dr)
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
ax.loglog(delta_r1,  errors1_v, 'bo-', label=f'FVM Q1 vertex-centered (slope = {slope_r1_v:.2f})', zorder=3)
ax.loglog(delta_r1c, errors1_c, 'rs-', label=f'FVM Q1 cell-centered   (slope = {slope_r1_c:.2f})', zorder=3)
c_ref = errors1_v[0] / delta_r1[0]**2
ax.loglog(delta_r1, c_ref * delta_r1**2, 'k--', alpha=0.4, label=r'$O(\Delta r^2)$')
for m in range(len(Mesh1)):
    label_text = f"{Mesh1[m][0]}x{Mesh1[m][1]}"
    ax.annotate(label_text, xy=(delta_r1[m], errors1_v[m]),
                xytext=(8, 8), textcoords='offset points', fontsize=8, color='blue',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
    ax.annotate(label_text, xy=(delta_r1c[m], errors1_c[m]),
                xytext=(8, -14), textcoords='offset points', fontsize=8, color='red',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax.set_xlabel(r'$\Delta r$'); ax.set_ylabel('Error')
ax.set_title('Q1 Structured: Vertex-centered FVM vs Cell-centered FVM')
ax.legend(); ax.grid(True, which='both', alpha=0.15)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_q1_vertex_vs_cell.png', bbox_inches='tight')

# Q1 vertex vs cell (dtheta)
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
ax.loglog(delta_theta1,  errors1_v, 'bo-', label=f'FVM Q1 vertex-centered (slope = {slope_th1_v:.2f})', zorder=3)
ax.loglog(delta_theta1c, errors1_c, 'rs-', label=f'FVM Q1 cell-centered   (slope = {slope_th1_c:.2f})', zorder=3)
c_ref = errors1_v[0] / delta_theta1[0]**2
ax.loglog(delta_theta1, c_ref * delta_theta1**2, 'k--', alpha=0.4, label=r'$O(\Delta\theta^2)$')
ax.set_xlabel(r'$\Delta\theta$'); ax.set_ylabel('Error')
ax.set_title('Q1 Structured: Vertex vs Cell-centered FVM (vs $\\Delta\\theta$)')
ax.legend(); ax.grid(True, which='both', alpha=0.15)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_q1_vertex_vs_cell_dtheta.png', bbox_inches='tight')

# P1 vertex vs cell (h_mean) - shows the dramatic order drop
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
ax.loglog(h2,   errors2_v, 'mo-', label=f'FVM P1 vertex-centered (slope = {slope_h2_v:.2f})', zorder=3, markersize=8)
ax.loglog(h2_c, errors2_c, 'rD-', label=f'FVM P1 cell-centered   (slope = {slope_h2_c:.2f})', zorder=3, markersize=8)
c_ref2 = errors2_v[0] / h2[0]**2
ax.loglog(h2, c_ref2 * h2**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
c_ref1 = errors2_c[0] / h2_c[0]
ax.loglog(h2_c, c_ref1 * h2_c, 'g:', alpha=0.5, label=r'$O(h)$')
for m in range(len(target_h)):
    label_text = f"h={target_h[m]}"
    ax.annotate(label_text, xy=(h2[m], errors2_v[m]),
                xytext=(8, 8), textcoords='offset points', fontsize=8, color='m',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
    ax.annotate(label_text, xy=(h2_c[m], errors2_c[m]),
                xytext=(8, -14), textcoords='offset points', fontsize=8, color='red',
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax.set_xlabel(r'$h_{mean}$'); ax.set_ylabel('Error')
ax.set_title('P1 Unstructured: Vertex-centered FVM vs Cell-centered FVM')
ax.legend(loc='upper left'); ax.grid(True, which='both', alpha=0.15)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_p1_vertex_vs_cell.png', bbox_inches='tight')

# Combined - all seven methods
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(1, 1, 1)
ax.loglog(delta_r1,  errors1_v,   'bo-',  label=f'FVM Q1 vertex  (slope = {slope_r1_v:.2f})', zorder=3)
ax.loglog(delta_r1c, errors1_c,   'b^--', label=f'FVM Q1 cell    (slope = {slope_r1_c:.2f})', zorder=3)
ax.loglog(h2,        errors2_v,   'mD-',  label=f'FVM P1 vertex  (slope = {slope_h2_v:.2f})', zorder=3)
ax.loglog(h2_c,      errors2_c,   'mv--', label=f'FVM P1 cell    (slope = {slope_h2_c:.2f})', zorder=3)
ax.loglog(delta_rFD, errorsFD,    'rs-',  label=f'FDM            (slope = {slope_rFD:.2f})',  zorder=3)
ax.loglog(delta_rFE, errorsFE,    'g^-',  label=f'FEM Q1         (slope = {slope_rFE:.2f})',  zorder=3)
ax.loglog(h2,        errorsFE_P1, 'cs-',  label=f'FEM P1         (slope = {slope_h_FE_P1:.2f})', zorder=3)
c_ref = errors1_v[0] / delta_r1[0]**2
ax.loglog(delta_r1, c_ref * delta_r1**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
ax.set_xlabel(r'$h$ (mesh size: $\Delta r$ or $h_{mean}$)'); ax.set_ylabel('Error')
ax.set_title('Combined: 4 FVM variants vs FDM vs FEM Q1 vs FEM P1')
ax.legend(loc='upper left', fontsize=8); ax.grid(True, which='both', alpha=0.15)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_combined_convergence.png', bbox_inches='tight')

# ==============================================================
# Mesh visualizations - cell-centered specific
# ==============================================================

# Q1 cell-centered mesh: cell faces + cell-center dots
fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx, (Nth, Nr) in enumerate(Mesh1c):
    dth = 2.0*np.pi / Nth
    dr  = 1.0 / Nr
    r_face  = np.zeros(Nr + 1)
    th_face = np.zeros(Nth + 1)
    for j in range(Nr + 1): r_face[j] = 1.0 + j*dr
    for i in range(Nth + 1): th_face[i] = i*dth
    Xg = np.zeros((Nth + 1, Nr + 1))
    Yg = np.zeros((Nth + 1, Nr + 1))
    for i in range(Nth + 1):
        for j in range(Nr + 1):
            Xg[i, j] = r_face[j] * np.cos(th_face[i])
            Yg[i, j] = r_face[j] * np.sin(th_face[i])
    ax = axes[idx]
    lw = 0.6 if Nth <= 81 else (0.3 if Nth <= 161 else 0.15)
    for j in range(Nr + 1):
        ax.plot(Xg[:, j], Yg[:, j], 'b-', linewidth=lw)
    for i in range(Nth + 1):
        ax.plot(Xg[i, :], Yg[i, :], 'b-', linewidth=lw)
    if Nth <= 81:                                                           # Cell-center dots for coarse mesh
        for i in range(Nth):
            for j in range(Nr):
                r_cc = 1.0 + (j+0.5)*dr
                th_cc = (i+0.5)*dth
                ax.plot(r_cc*np.cos(th_cc), r_cc*np.sin(th_cc), 'rx', markersize=2)
    ax.set_aspect('equal')
    ax.set_title(f'FVM Q1 cells: {Nth}x{Nr}  ({Nth*Nr} cells)')
    ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_q1_cell_meshes.png', dpi=200, bbox_inches='tight')

# P1 cell-centered mesh: triangle edges + centroid dots
fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx in range(len(target_h)):
    x_node, y_node, tri = mesh_data2[idx]
    cx_arr, cy_arr = mesh_centroids_c[idx]
    ax = axes[idx]
    lw_elem = [0.8, 0.4, 0.2][idx]
    edges = []
    for e in range(len(tri)):
        nds = tri[e]
        pts = [(x_node[nds[0]], y_node[nds[0]]),
               (x_node[nds[1]], y_node[nds[1]]),
               (x_node[nds[2]], y_node[nds[2]]),
               (x_node[nds[0]], y_node[nds[0]])]
        edges.append(pts)
    lc = LineCollection(edges, colors='m', linewidths=lw_elem)
    ax.add_collection(lc)
    if idx <= 1:
        ax.plot(cx_arr, cy_arr, 'rx', markersize=1.5)                       # Mark centroids on coarser meshes
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title(f'FVM P1 cells: h={target_h[idx]} ({len(tri)} cells)')
    ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_p1_cell_meshes.png', dpi=200, bbox_inches='tight')

# ==============================================================
# Contour plots: cell-centered solutions and errors at finest mesh
# ==============================================================

# Cell-centered Q1 solution at finest mesh: rebuild on a Nth x Nr grid of cell centers
Nth_f, Nr_f = Mesh1c[-1]
dth_f = 2.0*np.pi / Nth_f
dr_f  = 1.0 / Nr_f
th_c_f = np.array([(i + 0.5) * dth_f for i in range(Nth_f)])
r_c_f  = np.array([1.0 + (j + 0.5) * dr_f for j in range(Nr_f)])

# Re-solve the finest cell-centered Q1 to grab the solution
row_list = []; col_list = []; val_list = []
b = np.zeros(Nth_f * Nr_f)
for i in range(Nth_f):
    for j in range(Nr_f):
        k = i*Nr_f + j
        r_s_face = 1.0 + j*dr_f
        r_n_face = 1.0 + (j+1)*dr_f
        a_ew = np.log(r_n_face / r_s_face) / dth_f
        i_east = 0 if i+1==Nth_f else i+1
        i_west = Nth_f-1 if i-1==-1 else i-1
        k_e = i_east*Nr_f + j; k_w = i_west*Nr_f + j
        if j == Nr_f - 1:
            u_outer = 1.5 * np.sin(th_c_f[i])
            a_n = r_n_face * dth_f / (dr_f/2.0)
            row_list.append(k); col_list.append(k); val_list.append(-a_n)
            b[k] -= a_n * u_outer
        else:
            a_n = r_n_face * dth_f / dr_f
            k_n = i*Nr_f + (j+1)
            row_list += [k, k]; col_list += [k_n, k]; val_list += [a_n, -a_n]
        if j == 0:
            a_s = r_s_face * dth_f / (dr_f/2.0)
            row_list.append(k); col_list.append(k); val_list.append(-a_s)
        else:
            a_s = r_s_face * dth_f / dr_f
            k_s = i*Nr_f + (j-1)
            row_list += [k, k]; col_list += [k_s, k]; val_list += [a_s, -a_s]
        row_list += [k, k]; col_list += [k_e, k]; val_list += [a_ew, -a_ew]
        row_list += [k, k]; col_list += [k_w, k]; val_list += [a_ew, -a_ew]
A = sp.csc_matrix((val_list, (row_list, col_list)), shape=(Nth_f*Nr_f, Nth_f*Nr_f))
lu = spla.splu(A)
u_cc_q1 = lu.solve(b).reshape(Nth_f, Nr_f)
u_cc_q1_exact = np.zeros((Nth_f, Nr_f))
for i in range(Nth_f):
    for j in range(Nr_f):
        u_cc_q1_exact[i, j] = (r_c_f[j] - 1.0/r_c_f[j]) * np.sin(th_c_f[i])
err_cc_q1 = u_cc_q1 - u_cc_q1_exact

# Build X/Y grid for cell centers, then close the periodic seam
X_cc = np.zeros((Nth_f+1, Nr_f))
Y_cc = np.zeros((Nth_f+1, Nr_f))
U_cc = np.zeros((Nth_f+1, Nr_f))
E_cc = np.zeros((Nth_f+1, Nr_f))
for i in range(Nth_f):
    for j in range(Nr_f):
        X_cc[i, j] = r_c_f[j] * np.cos(th_c_f[i])
        Y_cc[i, j] = r_c_f[j] * np.sin(th_c_f[i])
        U_cc[i, j] = u_cc_q1[i, j]
        E_cc[i, j] = err_cc_q1[i, j]
X_cc[Nth_f, :] = X_cc[0, :]
Y_cc[Nth_f, :] = Y_cc[0, :]
U_cc[Nth_f, :] = U_cc[0, :]
E_cc[Nth_f, :] = E_cc[0, :]

fig, ax = plt.subplots(figsize=(8, 7))
cf = ax.contourf(X_cc, Y_cc, U_cc, levels=40, cmap='viridis')
fig.colorbar(cf, ax=ax, label='u')
ax.set_aspect('equal')
ax.set_title(f'Cell-centered FVM Q1 solution ({Nth_f}x{Nr_f} cells)')
ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_q1_cell_solution.png', dpi=200, bbox_inches='tight')

fig, ax = plt.subplots(figsize=(8, 7))
cf = ax.contourf(X_cc, Y_cc, np.abs(E_cc), levels=40, cmap='magma')
fig.colorbar(cf, ax=ax, label='|u - u_exact|')
ax.set_aspect('equal')
ax.set_title(f'Cell-centered FVM Q1 absolute error ({Nth_f}x{Nr_f} cells)')
ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_q1_cell_error.png', dpi=200, bbox_inches='tight')

# P1 cell-centered contour at finest mesh - plot using triangulation of centroids
x_node, y_node, tri = mesh_data2[-1]
cx_arr, cy_arr = mesh_centroids_c[-1]
u_cc_p1 = mesh_sol2_c[-1]
e_cc_p1 = mesh_err2_c[-1]

# Build a triangulation of the centroids for tricontourf
centroid_triang = mtri.Triangulation(cx_arr, cy_arr)

fig, ax = plt.subplots(figsize=(8, 7))
cf = ax.tricontourf(centroid_triang, u_cc_p1, levels=40, cmap='viridis')
fig.colorbar(cf, ax=ax, label='u')
ax.set_aspect('equal')
ax.set_title(f'Cell-centered FVM P1 solution (h={target_h[-1]}, {len(cx_arr)} cells)')
ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_p1_cell_solution.png', dpi=200, bbox_inches='tight')

fig, ax = plt.subplots(figsize=(8, 7))
cf = ax.tricontourf(centroid_triang, np.abs(e_cc_p1), levels=40, cmap='magma')
fig.colorbar(cf, ax=ax, label='|u - u_exact|')
ax.set_aspect('equal')
ax.set_title(f'Cell-centered FVM P1 absolute error (h={target_h[-1]}, {len(cx_arr)} cells)')
ax.set_xlabel('x'); ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_CellCentered/p3cc_fvm_p1_cell_error.png', dpi=200, bbox_inches='tight')

plt.show()
