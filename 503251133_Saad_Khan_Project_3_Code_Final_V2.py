import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import LineCollection
import gmsh
os.makedirs("Figures_Python_Project3_V2", exist_ok=True)                    # Create output folder for all V2 figures

# ============================================================
# Part 1: FVM Q1 structured (vertex-centered median-dual, quadrilateral)
# ============================================================

Mesh_struct = [(81, 41), (161, 81), (321, 161)]                             # (Nth, Nr) node grids shared by FVM Q1, FDM, FEM Q1

errors_fvm_q1   = np.zeros(len(Mesh_struct))                                # L2 error for each mesh
dr_fvm_q1       = np.zeros(len(Mesh_struct))                                # Radial spacing for each mesh
dth_fvm_q1      = np.zeros(len(Mesh_struct))                                # Angular spacing for each mesh

# Reference-coordinate midpoints of the 4 internal sub-CV segments (m_s -> centroid c)
# In (xi, eta): centroid = (0,0); m_0=(0,-1); m_1=(+1,0); m_2=(0,+1); m_3=(-1,0)
xi_seg  = np.array([0.0,  0.5,  0.0, -0.5])                                 # xi at midpoint of segment s = 0,1,2,3
eta_seg = np.array([-0.5, 0.0,  0.5,  0.0])                                 # eta at midpoint of segment s = 0,1,2,3

for m, (Nth, Nr) in enumerate(Mesh_struct):

    th  = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)                  # Angular grid (periodic, no repeated endpoint)
    r   = np.linspace(1.0, 2.0, Nr)                                         # Radial grid from r=1 to r=2
    dth = 2.0*np.pi / Nth                                                   # Angular spacing
    dr  = (2.0 - 1.0) / (Nr - 1)                                            # Radial spacing
    N   = Nth * Nr                                                          # Total number of nodes (unknowns)

    x_node = np.zeros(N)                                                    # Physical x-coordinate of each node
    y_node = np.zeros(N)                                                    # Physical y-coordinate of each node
    for i in range(Nth):                                                    # Loop over theta direction
        for j in range(Nr):                                                 # Loop over radial direction
            k = i*Nr + j                                                    # Map (i, j) to global node index k
            x_node[k] = r[j] * np.cos(th[i])                                # x = r*cos(theta)
            y_node[k] = r[j] * np.sin(th[i])                                # y = r*sin(theta)

    Ne  = Nth * (Nr - 1)                                                    # Number of Q1 elements (periodic wrap in theta)
    nec = np.zeros((Ne, 4), dtype=int)                                      # Element connectivity table (4 nodes per element)
    e = 0                                                                   # Element counter
    for i in range(Nth):                                                    # Loop over theta direction of elements
        if i + 1 == Nth:                                                    # Periodic wrap: if i is the last theta index
            i_next = 0                                                      # then the next column wraps to i=0
        else:
            i_next = i + 1                                                  # the next column is simply i+1
        for j in range(Nr - 1):                                             # Loop over radial direction of elements
            nec[e, 0] = i*Nr + j                                            # Local node 0 (xi=-1, eta=-1)
            nec[e, 1] = i_next*Nr + j                                       # Local node 1 (xi=+1, eta=-1)
            nec[e, 2] = i_next*Nr + (j+1)                                   # Local node 2 (xi=+1, eta=+1)
            nec[e, 3] = i*Nr + (j+1)                                        # Local node 3 (xi=-1, eta=+1)
            e += 1                                                          # Advance element counter

    row_list = []                                                           # Row indices for sparse matrix entries
    col_list = []                                                           # Column indices for sparse matrix entries
    val_list = []                                                           # Values of sparse matrix entries
    b = np.zeros(N)                                                         # Right-hand side vector b in A*u = b

    for e in range(Ne):                                                     # Loop over all Q1 elements
        nodes = nec[e]                                                      # Global node indices of this element
        xe = x_node[nodes]                                                  # x-coords of the 4 element vertices
        ye = y_node[nodes]                                                  # y-coords of the 4 element vertices

        cx = 0.25*(xe[0] + xe[1] + xe[2] + xe[3])                           # Element centroid x in physical space
        cy = 0.25*(ye[0] + ye[1] + ye[2] + ye[3])                           # Element centroid y in physical space

        mx = np.zeros(4)                                                    # Edge midpoint x-coordinates (m_0..m_3)
        my = np.zeros(4)                                                    # Edge midpoint y-coordinates (m_0..m_3)
        mx[0] = 0.5*(xe[0] + xe[1]); my[0] = 0.5*(ye[0] + ye[1])            # m_0 midpoint of edge v_0 -> v_1
        mx[1] = 0.5*(xe[1] + xe[2]); my[1] = 0.5*(ye[1] + ye[2])            # m_1 midpoint of edge v_1 -> v_2
        mx[2] = 0.5*(xe[2] + xe[3]); my[2] = 0.5*(ye[2] + ye[3])            # m_2 midpoint of edge v_2 -> v_3
        mx[3] = 0.5*(xe[3] + xe[0]); my[3] = 0.5*(ye[3] + ye[0])            # m_3 midpoint of edge v_3 -> v_0

        for s in range(4):                                                  # Loop over 4 internal sub-CV segments (m_s -> c)
            xi  = xi_seg[s]                                                 # Reference xi at segment midpoint
            eta = eta_seg[s]                                                # Reference eta at segment midpoint

            dN_dxi  = 0.25 * np.array([-(1-eta),  (1-eta), (1+eta), -(1+eta)])   # dN_a/dxi at (xi, eta)
            dN_deta = 0.25 * np.array([-(1-xi),  -(1+xi),  (1+xi),  (1-xi)])     # dN_a/deta at (xi, eta)

            J11 = np.sum(dN_dxi  * xe)                                      # Jacobian entry dx/dxi
            J12 = np.sum(dN_dxi  * ye)                                      # Jacobian entry dy/dxi
            J21 = np.sum(dN_deta * xe)                                      # Jacobian entry dx/deta
            J22 = np.sum(dN_deta * ye)                                      # Jacobian entry dy/deta
            detJ = J11*J22 - J12*J21                                        # Determinant of the Jacobian

            dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ                      # Shape function derivatives w.r.t. x
            dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ                      # Shape function derivatives w.r.t. y

            dx_seg = cx - mx[s]                                             # Segment tangent x: from m_s toward c
            dy_seg = cy - my[s]                                             # Segment tangent y: from m_s toward c
            n_x = dy_seg                                                    # 90 deg clockwise rotation -> outward normal area x
            n_y = -dx_seg                                                   # 90 deg clockwise rotation -> outward normal area y

            v_left  = s                                                     # SCV to the left of the m_s->c traversal
            v_right = (s + 1) % 4                                           # SCV to the right of the m_s->c traversal

            for a in range(4):                                              # Loop over 4 shape functions
                flux_coeff = dN_dx[a]*n_x + dN_dy[a]*n_y                    # Coefficient (grad N_a) . n_area
                row_list.append(nodes[v_left]);  col_list.append(nodes[a]); val_list.append( flux_coeff)
                row_list.append(nodes[v_right]); col_list.append(nodes[a]); val_list.append(-flux_coeff)

    dirichlet = np.zeros(N, dtype=bool)                                     # Boolean mask of Dirichlet nodes
    for i in range(Nth):                                                    # Loop over theta direction
        k = i*Nr + 0                                                        # Inner boundary node at r = 1
        dirichlet[k] = True                                                 # Mark as Dirichlet
        b[k] = 0.0                                                          # u = 0 at the inner wall
        k = i*Nr + (Nr - 1)                                                 # Outer boundary node at r = 2
        dirichlet[k] = True                                                 # Mark as Dirichlet
        b[k] = 1.5 * np.sin(th[i])                                          # u = 1.5*sin(theta) at the outer wall

    row_arr = np.array(row_list)                                            # Convert row list to array
    col_arr = np.array(col_list)                                            # Convert col list to array
    val_arr = np.array(val_list)                                            # Convert value list to array
    keep = ~dirichlet[row_arr]                                              # Keep only entries whose row is NOT Dirichlet
    row_arr = row_arr[keep]                                                 # Filter rows
    col_arr = col_arr[keep]                                                 # Filter cols
    val_arr = val_arr[keep]                                                 # Filter values
    dir_idx = np.where(dirichlet)[0]                                        # Indices of all Dirichlet nodes
    row_arr = np.concatenate([row_arr, dir_idx])                            # Add diagonal rows for Dirichlet
    col_arr = np.concatenate([col_arr, dir_idx])                            # Add diagonal cols for Dirichlet
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])              # Identity row diagonal = 1

    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))         # Build the sparse matrix A in CSC format
    lu = spla.splu(A)                                                       # Compute the LU factorisation of A
    u  = lu.solve(b)                                                        # Solve A*u = b
    u  = u.reshape(Nth, Nr)                                                 # Reshape the 1D solution to the 2D (theta, r) grid

    u_exact = np.zeros((Nth, Nr))                                           # Array for the analytical solution
    for i in range(Nth):                                                    # Loop over theta
        for j in range(Nr):                                                 # Loop over r
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])               # Exact: u = (r - 1/r)*sin(theta)

    diff  = u - u_exact                                                     # Pointwise difference
    error = np.linalg.norm(diff) / np.sqrt(N)                               # L2 error normalised by sqrt(N)

    errors_fvm_q1[m] = error                                                # Save error for this mesh
    dr_fvm_q1[m]     = dr                                                   # Save dr for this mesh
    dth_fvm_q1[m]    = dth                                                  # Save dtheta for this mesh

slope_r_fvm_q1  = np.polyfit(np.log(dr_fvm_q1),  np.log(errors_fvm_q1), 1)[0]   # Overall convergence order w.r.t. dr
slope_th_fvm_q1 = np.polyfit(np.log(dth_fvm_q1), np.log(errors_fvm_q1), 1)[0]   # Overall convergence order w.r.t. dtheta

# Cache the finest FVM Q1 solution for contour plots
finest_Nth, finest_Nr = Mesh_struct[-1]
u_fvm_q1_finest   = u.copy()
err_fvm_q1_finest = diff.copy()
r_fvm_q1_finest   = r.copy()
th_fvm_q1_finest  = th.copy()

# ============================================================
# Part 2: FVM P1 unstructured (vertex-centered median-dual, triangular)
# ============================================================

target_h_tri = [0.057, 0.028, 0.014]                                        # Target gmsh sizes giving ~3300, ~13000, ~52000 nodes

errors_fvm_p1   = np.zeros(len(target_h_tri))                               # L2 error for each triangular mesh (FVM P1)
h_tri           = np.zeros(len(target_h_tri))                               # Mean triangle edge length per mesh
N_nodes_tri     = np.zeros(len(target_h_tri), dtype=int)                    # Total node count per triangular mesh
N_elem_tri      = np.zeros(len(target_h_tri), dtype=int)                    # Total triangle count per mesh
mesh_data_tri   = []                                                        # Cache (x_node, y_node, tri) for visualization and reuse in FEM P1
mesh_sol_fvm_p1 = []                                                        # Cache FVM P1 numerical solution at each mesh
mesh_err_fvm_p1 = []                                                        # Cache FVM P1 pointwise error at each mesh

gmsh.initialize()                                                           # Start Gmsh (kept active through FEM P1 which reuses these meshes)
gmsh.option.setNumber("General.Terminal", 0)

for m, h_target in enumerate(target_h_tri):

    gmsh.clear()
    gmsh.model.add("annulus_tri_" + str(m))
    outer = gmsh.model.occ.addDisk(0, 0, 0, 2.0, 2.0)                       # Outer disk of radius 2
    inner = gmsh.model.occ.addDisk(0, 0, 0, 1.0, 1.0)                       # Inner disk of radius 1
    gmsh.model.occ.cut([(2, outer)], [(2, inner)])                          # Annulus = outer disk minus inner disk
    gmsh.model.occ.synchronize()

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h_target)         # Target minimum element size
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_target)         # Target maximum element size
    gmsh.option.setNumber("Mesh.RecombineAll", 0)                           # Keep triangles (do NOT recombine into quads)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)                           # Linear (P1) triangles
    gmsh.option.setNumber("Mesh.Algorithm", 6)                              # Frontal-Delaunay (nice quasi-regular triangles)
    gmsh.model.mesh.generate(2)                                             # Generate the 2D mesh

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()                  # Get node tags and coordinates from Gmsh
    node_coords = node_coords.reshape(-1, 3)
    N = len(node_tags)                                                      # Total number of nodes
    tag_to_idx = {}
    for i in range(N):
        tag_to_idx[int(node_tags[i])] = i
    x_node = node_coords[:, 0].copy()                                       # Physical x-coordinates of nodes
    y_node = node_coords[:, 1].copy()                                       # Physical y-coordinates of nodes

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2)
    tri_list = []
    unsupported_2d = []
    for t, tags, nds in zip(elem_types, elem_tags, elem_node_tags):
        if t == 2:                                                          # Element type 2 = 3-node triangle in Gmsh
            arr = np.array(nds, dtype=int).reshape(-1, 3)
            for row in arr:
                local_nodes = []
                for tag in row:
                    local_nodes.append(tag_to_idx[int(tag)])
                tri_list.append(local_nodes)
        elif len(tags) > 0:
            unsupported_2d.append((int(t), len(tags)))
    tri = np.array(tri_list, dtype=int)                                     # Triangle connectivity (Ne, 3)
    Ne = len(tri)                                                           # Number of triangles

    if unsupported_2d:
        raise RuntimeError(f"Gmsh generated unsupported 2D element types {unsupported_2d}; this solver expects only 3-node P1 triangles.")
    if Ne == 0:
        raise RuntimeError("Gmsh did not generate any 3-node P1 triangles.")

    row_list = []                                                           # Row indices for sparse matrix entries
    col_list = []                                                           # Column indices for sparse matrix entries
    val_list = []                                                           # Values of sparse matrix entries
    b = np.zeros(N)                                                         # Right-hand side vector

    for e in range(Ne):                                                     # Loop over all triangles
        nodes = tri[e]                                                      # Global node indices of this triangle
        xe = x_node[nodes]                                                  # x-coords of the 3 triangle vertices
        ye = y_node[nodes]                                                  # y-coords of the 3 triangle vertices

        AT2 = (xe[1]-xe[0])*(ye[2]-ye[0]) - (xe[2]-xe[0])*(ye[1]-ye[0])     # 2*A_T (signed area times 2)

        dN_dx = np.array([(ye[1]-ye[2]), (ye[2]-ye[0]), (ye[0]-ye[1])]) / AT2  # Constant grad N_a (x-component)
        dN_dy = np.array([(xe[2]-xe[1]), (xe[0]-xe[2]), (xe[1]-xe[0])]) / AT2  # Constant grad N_a (y-component)

        cx = (xe[0] + xe[1] + xe[2]) / 3.0                                  # Triangle centroid x
        cy = (ye[0] + ye[1] + ye[2]) / 3.0                                  # Triangle centroid y

        mx = np.zeros(3)                                                    # Edge midpoint x-coordinates (m_0..m_2)
        my = np.zeros(3)                                                    # Edge midpoint y-coordinates (m_0..m_2)
        mx[0] = 0.5*(xe[0] + xe[1]); my[0] = 0.5*(ye[0] + ye[1])            # m_0 midpoint of edge v_0 -> v_1
        mx[1] = 0.5*(xe[1] + xe[2]); my[1] = 0.5*(ye[1] + ye[2])            # m_1 midpoint of edge v_1 -> v_2
        mx[2] = 0.5*(xe[2] + xe[0]); my[2] = 0.5*(ye[2] + ye[0])            # m_2 midpoint of edge v_2 -> v_0

        for s in range(3):                                                  # Loop over 3 internal sub-CV segments (m_s -> c)
            dx_seg = cx - mx[s]                                             # Segment tangent x: from m_s toward c
            dy_seg = cy - my[s]                                             # Segment tangent y: from m_s toward c
            n_x = dy_seg                                                    # 90 deg clockwise rotation -> outward normal area x
            n_y = -dx_seg                                                   # 90 deg clockwise rotation -> outward normal area y

            v_left  = s                                                     # SCV to the left of the m_s -> c traversal
            v_right = (s + 1) % 3                                           # SCV to the right of the m_s -> c traversal

            for a in range(3):                                              # Loop over 3 P1 shape functions
                flux_coeff = dN_dx[a]*n_x + dN_dy[a]*n_y                    # Coefficient (grad N_a) . n_area  (exact for P1)
                row_list.append(nodes[v_left]);  col_list.append(nodes[a]); val_list.append( flux_coeff)
                row_list.append(nodes[v_right]); col_list.append(nodes[a]); val_list.append(-flux_coeff)

    r_at_node  = np.sqrt(x_node**2 + y_node**2)                             # r = sqrt(x^2 + y^2) at every node
    th_at_node = np.arctan2(y_node, x_node)                                 # theta at every node, in (-pi, pi]
    tol = 1e-6                                                              # Tolerance for boundary detection
    on_inner = np.abs(r_at_node - 1.0) < tol                                # Inner-boundary nodes: r = 1
    on_outer = np.abs(r_at_node - 2.0) < tol                                # Outer-boundary nodes: r = 2

    dirichlet = np.zeros(N, dtype=bool)
    for k in range(N):
        if on_inner[k]:
            dirichlet[k] = True
            b[k] = 0.0                                                      # u = 0 at the inner cylinder
        elif on_outer[k]:
            dirichlet[k] = True
            b[k] = 1.5 * np.sin(th_at_node[k])                              # u = 1.5*sin(theta) at the outer wall

    row_arr = np.array(row_list)
    col_arr = np.array(col_list)
    val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]
    col_arr = col_arr[keep]
    val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])

    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b)                                                        # Numerical solution at every node

    u_exact = np.zeros(N)
    for k in range(N):
        u_exact[k] = (r_at_node[k] - 1.0/r_at_node[k]) * np.sin(th_at_node[k])

    error = np.linalg.norm(u - u_exact) / np.sqrt(N)                        # L2 error normalised by sqrt(N)

    edge_lens = []                                                          # Collect all triangle edge lengths
    for e in range(Ne):
        nds = tri[e]
        for (a, c) in [(0, 1), (1, 2), (2, 0)]:
            dx = x_node[nds[a]] - x_node[nds[c]]
            dy = y_node[nds[a]] - y_node[nds[c]]
            edge_lens.append(np.sqrt(dx*dx + dy*dy))
    h_mean = float(np.mean(edge_lens))                                      # Mean edge length (effective h)

    errors_fvm_p1[m] = error                                                # Save L2 error
    h_tri[m]         = h_mean                                               # Save mean edge length
    N_nodes_tri[m]   = N                                                    # Save node count
    N_elem_tri[m]    = Ne                                                   # Save triangle count
    mesh_data_tri.append((x_node, y_node, tri))                             # Cache mesh for visualization and FEM P1 reuse
    mesh_sol_fvm_p1.append(u.copy())                                        # Cache solution for visualization
    mesh_err_fvm_p1.append(u - u_exact)                                     # Cache error for visualization

slope_h_fvm_p1 = np.polyfit(np.log(h_tri), np.log(errors_fvm_p1), 1)[0]     # Overall convergence order w.r.t. h_mean

# ============================================================
# Part 3: Finite Difference Method (5-point central, polar coords, structured)
# ============================================================

errors_fdm = np.zeros(len(Mesh_struct))                                     # L2 error for each mesh
dr_fdm     = np.zeros(len(Mesh_struct))                                     # Radial spacing for each mesh
dth_fdm    = np.zeros(len(Mesh_struct))                                     # Angular spacing for each mesh

for m, (Nth, Nr) in enumerate(Mesh_struct):

    r   = np.linspace(1.0, 2.0, Nr)                                         # Radial grid from r=1 to r=2
    th  = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)                  # Angular grid (periodic, no repeated endpoint)
    d_r  = r[1] - r[0]                                                      # Radial spacing
    d_th = th[1] - th[0]                                                    # Angular spacing
    N    = Nth * Nr                                                         # Total number of unknowns

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for i in range(Nth):
        for j in range(Nr):
            k = i*Nr + j

            if j == 0:                                                      # Inner boundary at r = 1
                row_list += [k]
                col_list += [k]
                val_list += [1.0]
                b[k] = 0.0

            elif j == Nr - 1:                                               # Outer boundary at r = 2
                row_list += [k]
                col_list += [k]
                val_list += [1.0]
                b[k] = 1.5 * np.sin(th[i])

            else:                                                           # Interior: 5-point Laplacian in polar coords
                rj  = r[j]
                aN  = (rj + d_r/2) / (rj * d_r**2)                          # Coefficient for outward neighbour (j+1)
                aS  = (rj - d_r/2) / (rj * d_r**2)                          # Coefficient for inward neighbour (j-1)
                aEW = 1.0 / (rj**2 * d_th**2)                               # Coefficient for both angular neighbours
                aC  = -(aN + aS + 2*aEW)                                    # Centre coefficient

                if i + 1 == Nth:
                    i_right = 0
                else:
                    i_right = i + 1
                if i - 1 == -1:
                    i_left = Nth - 1
                else:
                    i_left = i - 1

                row_list += [k, k, k, k, k]
                col_list += [i*Nr + j+1, i*Nr + j-1, i_right*Nr + j, i_left*Nr + j, k]
                val_list += [aN, aS, aEW, aEW, aC]

    A  = sp.csc_matrix((val_list, (row_list, col_list)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b)
    u  = u.reshape(Nth, Nr)

    u_exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])

    diff  = u - u_exact
    error = np.linalg.norm(diff) / np.sqrt(N)

    errors_fdm[m] = error
    dr_fdm[m]     = d_r
    dth_fdm[m]    = d_th

slope_r_fdm  = np.polyfit(np.log(dr_fdm),  np.log(errors_fdm), 1)[0]
slope_th_fdm = np.polyfit(np.log(dth_fdm), np.log(errors_fdm), 1)[0]

# ============================================================
# Part 4: FEM Q1 structured (Galerkin, 2x2 Gauss quadrature)
# ============================================================

errors_fem_q1 = np.zeros(len(Mesh_struct))
dr_fem_q1     = np.zeros(len(Mesh_struct))
dth_fem_q1    = np.zeros(len(Mesh_struct))

gp_q1 = np.array([-1.0/np.sqrt(3.0), 1.0/np.sqrt(3.0)])                     # 2-point Gauss-Legendre points on [-1, 1] (degree-3 exact)
gw_q1 = np.array([1.0, 1.0])                                                # 2-point Gauss-Legendre weights

for m, (Nth, Nr) in enumerate(Mesh_struct):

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
        Ke = np.zeros((4, 4))

        for ig in range(2):
            for jg in range(2):
                xi  = gp_q1[ig]
                eta = gp_q1[jg]
                wq  = gw_q1[ig] * gw_q1[jg]

                dN_dxi  = 0.25 * np.array([-(1-eta),  (1-eta), (1+eta), -(1+eta)])
                dN_deta = 0.25 * np.array([-(1-xi),  -(1+xi),  (1+xi),  (1-xi)])

                J11 = np.sum(dN_dxi  * xe)
                J12 = np.sum(dN_dxi  * ye)
                J21 = np.sum(dN_deta * xe)
                J22 = np.sum(dN_deta * ye)
                detJ = J11*J22 - J12*J21

                dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ
                dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ

                Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * detJ * wq

        for a in range(4):
            for c in range(4):
                row_list.append(nodes[a])
                col_list.append(nodes[c])
                val_list.append(Ke[a, c])

    dirichlet = np.zeros(N, dtype=bool)
    for i in range(Nth):
        k = i*Nr + 0
        dirichlet[k] = True
        b[k] = 0.0
        k = i*Nr + (Nr - 1)
        dirichlet[k] = True
        b[k] = 1.5 * np.sin(th[i])

    row_arr = np.array(row_list)
    col_arr = np.array(col_list)
    val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]
    col_arr = col_arr[keep]
    val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])

    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b)
    u  = u.reshape(Nth, Nr)

    u_exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])

    diff  = u - u_exact
    error = np.linalg.norm(diff) / np.sqrt(N)

    errors_fem_q1[m] = error
    dr_fem_q1[m]     = dr
    dth_fem_q1[m]    = dth

slope_r_fem_q1  = np.polyfit(np.log(dr_fem_q1),  np.log(errors_fem_q1), 1)[0]
slope_th_fem_q1 = np.polyfit(np.log(dth_fem_q1), np.log(errors_fem_q1), 1)[0]

# ============================================================
# Part 5: FEM P1 unstructured (Galerkin, 2nd order Gauss quadrature on triangle)
# Uses the SAME triangle meshes generated for FVM P1 - fair head-to-head with FVM P1
# ============================================================

errors_fem_p1   = np.zeros(len(target_h_tri))                               # L2 error for each P1 FEM mesh
mesh_sol_fem_p1 = []                                                        # Cache FEM P1 solution at each mesh
mesh_err_fem_p1 = []                                                        # Cache FEM P1 pointwise error at each mesh

gp_tri_xi  = np.array([0.5,      0.5,      0.0])                            # 2nd order Gauss quadrature on triangle: edge midpoints
gp_tri_eta = np.array([0.0,      0.5,      0.5])                            # in reference (xi, eta) with xi+eta <= 1
gw_tri     = np.array([1.0/6.0,  1.0/6.0,  1.0/6.0])                        # Weights (sum = 1/2 = reference area)

for m in range(len(target_h_tri)):

    x_node, y_node, tri = mesh_data_tri[m]                                  # Reuse the gmsh triangle mesh from FVM P1
    N  = len(x_node)                                                        # Total number of nodes
    Ne = len(tri)                                                           # Total number of triangles

    row_list = []                                                           # Row indices for sparse matrix entries
    col_list = []                                                           # Column indices for sparse matrix entries
    val_list = []                                                           # Values of sparse matrix entries
    b = np.zeros(N)                                                         # Right-hand side vector b in A*u = b

    for e in range(Ne):                                                     # Loop over all triangles
        nodes = tri[e]                                                      # Global node indices of this triangle
        xe = x_node[nodes]                                                  # x-coords of the 3 triangle vertices
        ye = y_node[nodes]                                                  # y-coords of the 3 triangle vertices
        Ke = np.zeros((3, 3))                                               # Local 3x3 element stiffness matrix

        dN_dxi_ref  = np.array([-1.0, 1.0, 0.0])                            # dN_a/dxi for P1 shape functions (constant)
        dN_deta_ref = np.array([-1.0, 0.0, 1.0])                            # dN_a/deta for P1 shape functions (constant)

        J11 = xe[1] - xe[0]                                                 # Jacobian dx/dxi (constant on triangle)
        J12 = ye[1] - ye[0]                                                 # Jacobian dy/dxi
        J21 = xe[2] - xe[0]                                                 # Jacobian dx/deta
        J22 = ye[2] - ye[0]                                                 # Jacobian dy/deta
        detJ = J11*J22 - J12*J21                                            # 2*A_T (signed area times 2)

        dN_dx = ( J22*dN_dxi_ref - J12*dN_deta_ref) / detJ                  # Constant physical-x derivatives of N_a
        dN_dy = (-J21*dN_dxi_ref + J11*dN_deta_ref) / detJ                  # Constant physical-y derivatives of N_a

        for q in range(3):                                                  # Loop over 3 Gauss points (2nd order)
            wq = gw_tri[q]                                                  # Quadrature weight (gradients constant, so xi/eta unused)
            Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * abs(detJ) * wq

        for a in range(3):
            for c in range(3):
                row_list.append(nodes[a])
                col_list.append(nodes[c])
                val_list.append(Ke[a, c])

    r_at_node  = np.sqrt(x_node**2 + y_node**2)                             # r = sqrt(x^2 + y^2) at every node
    th_at_node = np.arctan2(y_node, x_node)                                 # theta at every node, in (-pi, pi]
    tol = 1e-6                                                              # Tolerance for boundary detection
    on_inner = np.abs(r_at_node - 1.0) < tol                                # Inner-boundary nodes: r = 1
    on_outer = np.abs(r_at_node - 2.0) < tol                                # Outer-boundary nodes: r = 2

    dirichlet = np.zeros(N, dtype=bool)
    for k in range(N):
        if on_inner[k]:
            dirichlet[k] = True
            b[k] = 0.0                                                      # u = 0 at the inner cylinder
        elif on_outer[k]:
            dirichlet[k] = True
            b[k] = 1.5 * np.sin(th_at_node[k])                              # u = 1.5*sin(theta) at the outer wall

    row_arr = np.array(row_list)
    col_arr = np.array(col_list)
    val_arr = np.array(val_list)
    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]
    col_arr = col_arr[keep]
    val_arr = val_arr[keep]
    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])

    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))
    lu = spla.splu(A)
    u  = lu.solve(b)

    u_exact = np.zeros(N)
    for k in range(N):
        u_exact[k] = (r_at_node[k] - 1.0/r_at_node[k]) * np.sin(th_at_node[k])

    errors_fem_p1[m] = np.linalg.norm(u - u_exact) / np.sqrt(N)
    mesh_sol_fem_p1.append(u.copy())
    mesh_err_fem_p1.append(u - u_exact)

gmsh.finalize()                                                             # End Gmsh (all unstructured meshes generated)

slope_h_fem_p1 = np.polyfit(np.log(h_tri), np.log(errors_fem_p1), 1)[0]     # Overall convergence order w.r.t. h_mean

# ============================================================
# Convergence tables
# ============================================================

print("=== Table 1: FVM Q1 structured (vertex-centered median-dual) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh_struct)):
    mesh_str = str(Mesh_struct[m][0]) + " x " + str(Mesh_struct[m][1])
    dr_str   = f"{dr_fvm_q1[m]:.6f}"
    dth_str  = f"{dth_fvm_q1[m]:.6f}"
    err_str  = f"{errors_fvm_q1[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errors_fvm_q1[m-1]/errors_fvm_q1[m]) / np.log(dr_fvm_q1[m-1] /dr_fvm_q1[m])
        rate_th_val = np.log(errors_fvm_q1[m-1]/errors_fvm_q1[m]) / np.log(dth_fvm_q1[m-1]/dth_fvm_q1[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")
print(f"  Overall convergence order (dr)     : {slope_r_fvm_q1:.2f}")
print(f"  Overall convergence order (dtheta) : {slope_th_fvm_q1:.2f}")

print("\n=== Table 2: FVM P1 unstructured (vertex-centered median-dual, Gmsh triangles) ===")
print(f"{'Nodes':<10} {'Triangles':<12} {'h_mean':<12} {'Error':<12} {'Rate_h':<10}")
for m in range(len(target_h_tri)):
    err_str = f"{errors_fvm_p1[m]:.4e}"
    h_str   = f"{h_tri[m]:.6f}"
    if m == 0:
        rate_h_str = "---"
    else:
        rate_h_val = np.log(errors_fvm_p1[m-1]/errors_fvm_p1[m]) / np.log(h_tri[m-1]/h_tri[m])
        rate_h_str = f"{rate_h_val:.2f}"
    print(f"{N_nodes_tri[m]:<10} {N_elem_tri[m]:<12} {h_str:<12} {err_str:<12} {rate_h_str:<10}")
print(f"  Overall convergence order (h) : {slope_h_fvm_p1:.2f}")

print("\n=== Table 3: FDM structured (5-point central, polar coords) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh_struct)):
    mesh_str = str(Mesh_struct[m][0]) + " x " + str(Mesh_struct[m][1])
    dr_str   = f"{dr_fdm[m]:.6f}"
    dth_str  = f"{dth_fdm[m]:.6f}"
    err_str  = f"{errors_fdm[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errors_fdm[m-1]/errors_fdm[m]) / np.log(dr_fdm[m-1] /dr_fdm[m])
        rate_th_val = np.log(errors_fdm[m-1]/errors_fdm[m]) / np.log(dth_fdm[m-1]/dth_fdm[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")
print(f"  Overall convergence order (dr)     : {slope_r_fdm:.2f}")
print(f"  Overall convergence order (dtheta) : {slope_th_fdm:.2f}")

print("\n=== Table 4: FEM Q1 structured (Galerkin, 2x2 Gauss) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh_struct)):
    mesh_str = str(Mesh_struct[m][0]) + " x " + str(Mesh_struct[m][1])
    dr_str   = f"{dr_fem_q1[m]:.6f}"
    dth_str  = f"{dth_fem_q1[m]:.6f}"
    err_str  = f"{errors_fem_q1[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errors_fem_q1[m-1]/errors_fem_q1[m]) / np.log(dr_fem_q1[m-1] /dr_fem_q1[m])
        rate_th_val = np.log(errors_fem_q1[m-1]/errors_fem_q1[m]) / np.log(dth_fem_q1[m-1]/dth_fem_q1[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")
print(f"  Overall convergence order (dr)     : {slope_r_fem_q1:.2f}")
print(f"  Overall convergence order (dtheta) : {slope_th_fem_q1:.2f}")

print("\n=== Table 5: FEM P1 unstructured (Galerkin, 3-pt Gauss, degree-2 exact) ===")
print(f"{'Nodes':<10} {'Triangles':<12} {'h_mean':<12} {'Error':<12} {'Rate_h':<10}")
for m in range(len(target_h_tri)):
    err_str = f"{errors_fem_p1[m]:.4e}"
    h_str   = f"{h_tri[m]:.6f}"
    if m == 0:
        rate_h_str = "---"
    else:
        rate_h_val = np.log(errors_fem_p1[m-1]/errors_fem_p1[m]) / np.log(h_tri[m-1]/h_tri[m])
        rate_h_str = f"{rate_h_val:.2f}"
    print(f"{N_nodes_tri[m]:<10} {N_elem_tri[m]:<12} {h_str:<12} {err_str:<12} {rate_h_str:<10}")
print(f"  Overall convergence order (h) : {slope_h_fem_p1:.2f}")

print("\n=== Table 6: Head-to-head FVM P1 vs FEM P1 (identical triangular meshes) ===")
print(f"{'Nodes':<10} {'h_mean':<12} {'FVM P1':<16} {'FEM P1':<16} {'|diff|':<14}")
for m in range(len(target_h_tri)):
    diff_str = f"{abs(errors_fvm_p1[m] - errors_fem_p1[m]):.4e}"
    print(f"{N_nodes_tri[m]:<10} {h_tri[m]:<12.6f} {errors_fvm_p1[m]:<16.4e} {errors_fem_p1[m]:<16.4e} {diff_str:<14}")
print(f"  FVM P1 slope (h) : {slope_h_fvm_p1:.2f}    FEM P1 slope (h) : {slope_h_fem_p1:.2f}")

print("\n=== Table 7: Combined summary of all five methods ===")
print(f"{'Mesh idx':<10} {'FVM Q1':<14} {'FVM P1':<14} {'FDM':<14} {'FEM Q1':<14} {'FEM P1':<14}")
for m in range(len(Mesh_struct)):
    line  = f"{m:<10} "
    line += f"{errors_fvm_q1[m]:<14.4e} "
    line += f"{errors_fvm_p1[m]:<14.4e} "
    line += f"{errors_fdm[m]:<14.4e} "
    line += f"{errors_fem_q1[m]:<14.4e} "
    line += f"{errors_fem_p1[m]:<14.4e}"
    print(line)
print(f"{'Slope':<10} "
      f"{slope_r_fvm_q1:<14.2f} "
      f"{slope_h_fvm_p1:<14.2f} "
      f"{slope_r_fdm:<14.2f} "
      f"{slope_r_fem_q1:<14.2f} "
      f"{slope_h_fem_p1:<14.2f}")

# ============================================================
# Convergence plots (9 plots)
# ============================================================

# ----- Plot 1: FVM Q1 (structured) vs Delta_R -----
fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)
ax1.loglog(dr_fvm_q1, errors_fvm_q1, 'bo-', label='FVM Q1 (median-dual)', zorder=3)
c_ref = errors_fvm_q1[0] / dr_fvm_q1[0]**2
ax1.loglog(dr_fvm_q1, c_ref * dr_fvm_q1**2, 'k--', alpha=0.4, label=r'$O(\Delta r^2)$')
for m in range(len(Mesh_struct)):
    label_text = str(Mesh_struct[m][0]) + "x" + str(Mesh_struct[m][1])
    ax1.annotate(label_text, xy=(dr_fvm_q1[m], errors_fvm_q1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax1.set_xlabel(r'$\Delta r$')
ax1.set_ylabel('Error')
ax1.set_title(r'FVM Q1 (median-dual) - Convergence vs $\Delta r$  (slope = ' + str(round(slope_r_fvm_q1, 2)) + ')')
ax1.legend()
ax1.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_01_fvm_q1_convergence_dr.png', bbox_inches='tight')

# ----- Plot 2: FVM Q1 (structured) vs Delta_Theta -----
fig2 = plt.figure()
ax2 = fig2.add_subplot(1, 1, 1)
ax2.loglog(dth_fvm_q1, errors_fvm_q1, 'bo-', label='FVM Q1 (median-dual)', zorder=3)
c_ref2 = errors_fvm_q1[0] / dth_fvm_q1[0]**2
ax2.loglog(dth_fvm_q1, c_ref2 * dth_fvm_q1**2, 'k--', alpha=0.4, label=r'$O(\Delta\theta^2)$')
for m in range(len(Mesh_struct)):
    label_text = str(Mesh_struct[m][0]) + "x" + str(Mesh_struct[m][1])
    ax2.annotate(label_text, xy=(dth_fvm_q1[m], errors_fvm_q1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax2.set_xlabel(r'$\Delta\theta$')
ax2.set_ylabel('Error')
ax2.set_title(r'FVM Q1 (median-dual) - Convergence vs $\Delta\theta$  (slope = ' + str(round(slope_th_fvm_q1, 2)) + ')')
ax2.legend()
ax2.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_02_fvm_q1_convergence_dtheta.png', bbox_inches='tight')

# ----- Plot 3: Structured methods (FVM Q1, FDM, FEM Q1) vs Delta_R -----
fig3 = plt.figure()
ax3 = fig3.add_subplot(1, 1, 1)
ax3.loglog(dr_fvm_q1, errors_fvm_q1, 'bo-', label='FVM Q1 (slope = ' + str(round(slope_r_fvm_q1, 2)) + ')', zorder=3)
ax3.loglog(dr_fdm,    errors_fdm,    'rs-', label='FDM (slope = '    + str(round(slope_r_fdm,    2)) + ')', zorder=3)
ax3.loglog(dr_fem_q1, errors_fem_q1, 'g^-', label='FEM Q1 (slope = ' + str(round(slope_r_fem_q1, 2)) + ')', zorder=3)
c_ref3 = errors_fvm_q1[0] / dr_fvm_q1[0]**2
ax3.loglog(dr_fvm_q1, c_ref3 * dr_fvm_q1**2, 'k--', alpha=0.4, label=r'$O(\Delta r^2)$')
for m in range(len(Mesh_struct)):
    label_text = str(Mesh_struct[m][0]) + "x" + str(Mesh_struct[m][1])
    ax3.annotate(label_text, xy=(dr_fvm_q1[m], errors_fvm_q1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax3.set_xlabel(r'$\Delta r$')
ax3.set_ylabel('Error')
ax3.set_title(r'Structured Methods Convergence vs $\Delta r$ (FVM Q1 vs FDM vs FEM Q1)')
ax3.legend(loc='upper left')
ax3.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_03_structured_convergence_dr.png', bbox_inches='tight')

# ----- Plot 4: Structured methods (FVM Q1, FDM, FEM Q1) vs Delta_Theta -----
fig4 = plt.figure()
ax4 = fig4.add_subplot(1, 1, 1)
ax4.loglog(dth_fvm_q1, errors_fvm_q1, 'bo-', label='FVM Q1 (slope = ' + str(round(slope_th_fvm_q1, 2)) + ')', zorder=3)
ax4.loglog(dth_fdm,    errors_fdm,    'rs-', label='FDM (slope = '    + str(round(slope_th_fdm,    2)) + ')', zorder=3)
ax4.loglog(dth_fem_q1, errors_fem_q1, 'g^-', label='FEM Q1 (slope = ' + str(round(slope_th_fem_q1, 2)) + ')', zorder=3)
c_ref4 = errors_fvm_q1[0] / dth_fvm_q1[0]**2
ax4.loglog(dth_fvm_q1, c_ref4 * dth_fvm_q1**2, 'k--', alpha=0.4, label=r'$O(\Delta\theta^2)$')
for m in range(len(Mesh_struct)):
    label_text = str(Mesh_struct[m][0]) + "x" + str(Mesh_struct[m][1])
    ax4.annotate(label_text, xy=(dth_fvm_q1[m], errors_fvm_q1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax4.set_xlabel(r'$\Delta\theta$')
ax4.set_ylabel('Error')
ax4.set_title(r'Structured Methods Convergence vs $\Delta\theta$ (FVM Q1 vs FDM vs FEM Q1)')
ax4.legend(loc='upper left')
ax4.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_04_structured_convergence_dtheta.png', bbox_inches='tight')

# ----- Plot 5: FEM P1 triangular (unstructured) vs h_mean -----
fig5 = plt.figure()
ax5 = fig5.add_subplot(1, 1, 1)
ax5.loglog(h_tri, errors_fem_p1, 'cs-', label='FEM P1 (Galerkin, 3-pt Gauss)', zorder=3)
c_ref5 = errors_fem_p1[0] / h_tri[0]**2
ax5.loglog(h_tri, c_ref5 * h_tri**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
for m in range(len(target_h_tri)):
    label_text = "h=" + str(target_h_tri[m])
    ax5.annotate(label_text, xy=(h_tri[m], errors_fem_p1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax5.set_xlabel(r'$h_{mean}$')
ax5.set_ylabel('Error')
ax5.set_title(r'FEM P1 (triangular, unstructured) - Convergence vs $h_{mean}$ (slope = ' + str(round(slope_h_fem_p1, 2)) + ')')
ax5.legend(loc='upper left')
ax5.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_05_fem_p1_convergence_h.png', bbox_inches='tight')

# ----- Plot 6: FVM P1 triangular (unstructured) vs h_mean -----
fig6 = plt.figure()
ax6 = fig6.add_subplot(1, 1, 1)
ax6.loglog(h_tri, errors_fvm_p1, 'mo-', label='FVM P1 (median-dual)', zorder=3)
c_ref6 = errors_fvm_p1[0] / h_tri[0]**2
ax6.loglog(h_tri, c_ref6 * h_tri**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
for m in range(len(target_h_tri)):
    label_text = "h=" + str(target_h_tri[m])
    ax6.annotate(label_text, xy=(h_tri[m], errors_fvm_p1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax6.set_xlabel(r'$h_{mean}$')
ax6.set_ylabel('Error')
ax6.set_title(r'FVM P1 (triangular, unstructured) - Convergence vs $h_{mean}$ (slope = ' + str(round(slope_h_fvm_p1, 2)) + ')')
ax6.legend(loc='upper left')
ax6.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_06_fvm_p1_convergence_h.png', bbox_inches='tight')

# ----- Plot 7: Triangular unstructured comparison FEM P1 vs FVM P1 vs h_mean -----
fig7 = plt.figure()
ax7 = fig7.add_subplot(1, 1, 1)
ax7.loglog(h_tri, errors_fvm_p1, 'mo-',  label='FVM P1 (median-dual)        slope = ' + str(round(slope_h_fvm_p1, 2)), zorder=3, markersize=9)
ax7.loglog(h_tri, errors_fem_p1, 'cs--', label='FEM P1 (Galerkin, 3-pt Gauss) slope = ' + str(round(slope_h_fem_p1, 2)), zorder=4, markersize=6)
c_ref7 = errors_fvm_p1[0] / h_tri[0]**2
ax7.loglog(h_tri, c_ref7 * h_tri**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
for m in range(len(target_h_tri)):
    label_text = "h=" + str(target_h_tri[m])
    ax7.annotate(label_text, xy=(h_tri[m], errors_fvm_p1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax7.set_xlabel(r'$h_{mean}$')
ax7.set_ylabel('Error')
ax7.set_title('Triangular Unstructured Comparison: FEM P1 vs FVM P1')
ax7.legend(loc='upper left')
ax7.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_07_triangular_unstructured_convergence_h.png', bbox_inches='tight')

# ----- Plot 8: ALL METHODS COMPARISON vs Delta_R (structured) and h_mean (unstructured) -----
fig8 = plt.figure()
ax8 = fig8.add_subplot(1, 1, 1)
ax8.loglog(dr_fvm_q1, errors_fvm_q1, 'bo-', label='FVM Q1 structured  (slope = ' + str(round(slope_r_fvm_q1, 2)) + ')', zorder=3)
ax8.loglog(dr_fdm,    errors_fdm,    'rs-', label='FDM structured       (slope = ' + str(round(slope_r_fdm,    2)) + ')', zorder=3)
ax8.loglog(dr_fem_q1, errors_fem_q1, 'g^-', label='FEM Q1 structured    (slope = ' + str(round(slope_r_fem_q1, 2)) + ')', zorder=3)
ax8.loglog(h_tri,     errors_fvm_p1, 'mD-', label='FVM P1 unstructured  (slope = ' + str(round(slope_h_fvm_p1, 2)) + ')', zorder=3)
ax8.loglog(h_tri,     errors_fem_p1, 'cs-', label='FEM P1 unstructured  (slope = ' + str(round(slope_h_fem_p1, 2)) + ')', zorder=3)
all_h = np.concatenate([dr_fvm_q1, h_tri])
c_ref8 = errors_fvm_q1[0] / dr_fvm_q1[0]**2
ax8.loglog(np.sort(all_h), c_ref8 * np.sort(all_h)**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
ax8.set_xlabel(r'Mesh size  $h$  ($\Delta r$ for structured, $h_{mean}$ for unstructured)')
ax8.set_ylabel('Error')
ax8.set_title(r'All Methods Comparison vs $\Delta r$ & $h_{mean}$')
ax8.legend(loc='upper left', fontsize=8)
ax8.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_08_all_methods_convergence_dr_h.png', bbox_inches='tight')

# ----- Plot 9: ALL METHODS COMPARISON vs Delta_Theta (structured) and h_mean (unstructured) -----
fig9 = plt.figure()
ax9 = fig9.add_subplot(1, 1, 1)
ax9.loglog(dth_fvm_q1, errors_fvm_q1, 'bo-', label='FVM Q1 structured  (slope = ' + str(round(slope_th_fvm_q1, 2)) + ')', zorder=3)
ax9.loglog(dth_fdm,    errors_fdm,    'rs-', label='FDM structured       (slope = ' + str(round(slope_th_fdm,    2)) + ')', zorder=3)
ax9.loglog(dth_fem_q1, errors_fem_q1, 'g^-', label='FEM Q1 structured    (slope = ' + str(round(slope_th_fem_q1, 2)) + ')', zorder=3)
ax9.loglog(h_tri,      errors_fvm_p1, 'mD-', label='FVM P1 unstructured  (slope = ' + str(round(slope_h_fvm_p1,  2)) + ')', zorder=3)
ax9.loglog(h_tri,      errors_fem_p1, 'cs-', label='FEM P1 unstructured  (slope = ' + str(round(slope_h_fem_p1,  2)) + ')', zorder=3)
all_h2 = np.concatenate([dth_fvm_q1, h_tri])
c_ref9 = errors_fvm_q1[0] / dth_fvm_q1[0]**2
ax9.loglog(np.sort(all_h2), c_ref9 * np.sort(all_h2)**2, 'k--', alpha=0.4, label=r'$O(h^2)$')
ax9.set_xlabel(r'Mesh size  $h$  ($\Delta\theta$ for structured, $h_{mean}$ for unstructured)')
ax9.set_ylabel('Error')
ax9.set_title(r'All Methods Comparison vs $\Delta\theta$ & $h_{mean}$')
ax9.legend(loc='upper left', fontsize=8)
ax9.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_09_all_methods_convergence_dtheta_h.png', bbox_inches='tight')

# ============================================================
# Mesh visualizations
# ============================================================

# --- 3-panel FVM Q1 structured meshes ---
figm1, axesm1 = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx, (Nth, Nr) in enumerate(Mesh_struct):
    th_loc = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    r_loc  = np.linspace(1.0, 2.0, Nr)
    Xg = np.zeros((Nth + 1, Nr))
    Yg = np.zeros((Nth + 1, Nr))
    for i in range(Nth):
        for j in range(Nr):
            Xg[i, j] = r_loc[j] * np.cos(th_loc[i])
            Yg[i, j] = r_loc[j] * np.sin(th_loc[i])
    Xg[Nth, :] = Xg[0, :]
    Yg[Nth, :] = Yg[0, :]

    ax = axesm1[idx]
    if Nth <= 81:
        lw = 0.6
    elif Nth <= 161:
        lw = 0.3
    else:
        lw = 0.15
    for j in range(Nr):
        ax.plot(Xg[:, j], Yg[:, j], 'b-', linewidth=lw)
    for i in range(Nth + 1):
        ax.plot(Xg[i, :], Yg[i, :], 'b-', linewidth=lw)
    if Nth <= 81:
        ax.plot(Xg[:Nth, :].ravel(), Yg[:Nth, :].ravel(), 'ko', markersize=1.2)
    ax.set_aspect('equal')
    ax.set_title('FVM Q1 mesh: ' + str(Nth) + 'x' + str(Nr) + '  (' + str(Nth*(Nr-1)) + ' elements)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_mesh_fvm_q1_meshes.png', dpi=200, bbox_inches='tight')

# --- 3-panel FVM P1 unstructured meshes ---
figm2, axesm2 = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx in range(len(target_h_tri)):
    x_node, y_node, tri = mesh_data_tri[idx]
    ax = axesm2[idx]

    if idx == 0:
        lw_elem = 0.8
    elif idx == 1:
        lw_elem = 0.4
    else:
        lw_elem = 0.2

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
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title('FVM P1 mesh: h=' + str(target_h_tri[idx]) + ' (' + str(len(tri)) + ' tris, ' + str(N_nodes_tri[idx]) + ' nodes)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_mesh_fvm_p1_meshes.png', dpi=200, bbox_inches='tight')

# --- 3-panel FEM P1 unstructured meshes (same triangle meshes, cyan to match plot colour) ---
figm3, axesm3 = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx in range(len(target_h_tri)):
    x_node, y_node, tri = mesh_data_tri[idx]
    ax = axesm3[idx]

    if idx == 0:
        lw_elem = 0.8
    elif idx == 1:
        lw_elem = 0.4
    else:
        lw_elem = 0.2

    edges = []
    for e in range(len(tri)):
        nds = tri[e]
        pts = [(x_node[nds[0]], y_node[nds[0]]),
               (x_node[nds[1]], y_node[nds[1]]),
               (x_node[nds[2]], y_node[nds[2]]),
               (x_node[nds[0]], y_node[nds[0]])]
        edges.append(pts)

    lc = LineCollection(edges, colors='c', linewidths=lw_elem)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title('FEM P1 mesh: h=' + str(target_h_tri[idx]) + ' (' + str(len(tri)) + ' tris, ' + str(N_nodes_tri[idx]) + ' nodes)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_mesh_fem_p1_meshes.png', dpi=200, bbox_inches='tight')

# --- Individual 4K FVM Q1 mesh plots ---
for idx, (Nth, Nr) in enumerate(Mesh_struct):
    th_loc = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    r_loc  = np.linspace(1.0, 2.0, Nr)
    Xg = np.zeros((Nth + 1, Nr))
    Yg = np.zeros((Nth + 1, Nr))
    for i in range(Nth):
        for j in range(Nr):
            Xg[i, j] = r_loc[j] * np.cos(th_loc[i])
            Yg[i, j] = r_loc[j] * np.sin(th_loc[i])
    Xg[Nth, :] = Xg[0, :]
    Yg[Nth, :] = Yg[0, :]

    fig, ax = plt.subplots(figsize=(19.2, 19.2))
    lw = 0.6 if Nth <= 81 else (0.3 if Nth <= 161 else 0.15)
    for j in range(Nr):
        ax.plot(Xg[:, j], Yg[:, j], 'b-', linewidth=lw)
    for i in range(Nth + 1):
        ax.plot(Xg[i, :], Yg[i, :], 'b-', linewidth=lw)
    if Nth <= 81:
        ax.plot(Xg[:Nth, :].ravel(), Yg[:Nth, :].ravel(), 'ko', markersize=1.2)
    ax.set_aspect('equal')
    ax.set_title('FVM Q1 mesh: ' + str(Nth) + 'x' + str(Nr) + '  (' + str(Nth*(Nr-1)) + ' elements)', fontsize=20)
    ax.set_xlabel('x', fontsize=16)
    ax.set_ylabel('y', fontsize=16)
    plt.tight_layout()
    plt.savefig('Figures_Python_Project3_V2/p3v2_mesh_fvm_q1_' + str(Nth) + 'x' + str(Nr) + '.png', dpi=200, bbox_inches='tight')
    plt.close()

# --- Individual 4K FVM P1 mesh plots ---
for idx in range(len(target_h_tri)):
    x_node, y_node, tri = mesh_data_tri[idx]
    lw_elem = [0.8, 0.4, 0.2][idx]

    edges = []
    for e in range(len(tri)):
        nds = tri[e]
        pts = [(x_node[nds[0]], y_node[nds[0]]),
               (x_node[nds[1]], y_node[nds[1]]),
               (x_node[nds[2]], y_node[nds[2]]),
               (x_node[nds[0]], y_node[nds[0]])]
        edges.append(pts)

    fig, ax = plt.subplots(figsize=(19.2, 19.2))
    lc = LineCollection(edges, colors='m', linewidths=lw_elem)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title('FVM P1 mesh: h=' + str(target_h_tri[idx]) + ' (' + str(len(tri)) + ' tris, ' + str(N_nodes_tri[idx]) + ' nodes)', fontsize=20)
    ax.set_xlabel('x', fontsize=16)
    ax.set_ylabel('y', fontsize=16)
    plt.tight_layout()
    plt.savefig('Figures_Python_Project3_V2/p3v2_mesh_fvm_p1_h' + str(target_h_tri[idx]) + '.png', dpi=200, bbox_inches='tight')
    plt.close()

# --- Individual 4K FEM P1 mesh plots (same triangle meshes, cyan) ---
for idx in range(len(target_h_tri)):
    x_node, y_node, tri = mesh_data_tri[idx]
    lw_elem = [0.8, 0.4, 0.2][idx]

    edges = []
    for e in range(len(tri)):
        nds = tri[e]
        pts = [(x_node[nds[0]], y_node[nds[0]]),
               (x_node[nds[1]], y_node[nds[1]]),
               (x_node[nds[2]], y_node[nds[2]]),
               (x_node[nds[0]], y_node[nds[0]])]
        edges.append(pts)

    fig, ax = plt.subplots(figsize=(19.2, 19.2))
    lc = LineCollection(edges, colors='c', linewidths=lw_elem)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title('FEM P1 mesh: h=' + str(target_h_tri[idx]) + ' (' + str(len(tri)) + ' tris, ' + str(N_nodes_tri[idx]) + ' nodes)', fontsize=20)
    ax.set_xlabel('x', fontsize=16)
    ax.set_ylabel('y', fontsize=16)
    plt.tight_layout()
    plt.savefig('Figures_Python_Project3_V2/p3v2_mesh_fem_p1_h' + str(target_h_tri[idx]) + '.png', dpi=200, bbox_inches='tight')
    plt.close()

# ============================================================
# Contour plots: numerical solution and pointwise error at finest mesh of each method
# ============================================================

# --- FVM Q1 finest (structured) ---
Nth_f = finest_Nth
Nr_f  = finest_Nr
th_f  = th_fvm_q1_finest
r_f   = r_fvm_q1_finest
X_q1  = np.zeros((Nth_f + 1, Nr_f))
Y_q1  = np.zeros((Nth_f + 1, Nr_f))
U_q1  = np.zeros((Nth_f + 1, Nr_f))
E_q1  = np.zeros((Nth_f + 1, Nr_f))
for i in range(Nth_f):
    for j in range(Nr_f):
        X_q1[i, j] = r_f[j]*np.cos(th_f[i])
        Y_q1[i, j] = r_f[j]*np.sin(th_f[i])
        U_q1[i, j] = u_fvm_q1_finest[i, j]
        E_q1[i, j] = err_fvm_q1_finest[i, j]
X_q1[Nth_f, :] = X_q1[0, :]                                                 # Close the periodic seam for plotting
Y_q1[Nth_f, :] = Y_q1[0, :]
U_q1[Nth_f, :] = U_q1[0, :]
E_q1[Nth_f, :] = E_q1[0, :]

figc1, axc1 = plt.subplots(figsize=(8, 7))
cfc1 = axc1.contourf(X_q1, Y_q1, U_q1, levels=40, cmap='viridis')
figc1.colorbar(cfc1, ax=axc1, label='u')
axc1.set_aspect('equal')
axc1.set_title('FVM Q1 solution at ' + str(finest_Nth) + 'x' + str(finest_Nr))
axc1.set_xlabel('x')
axc1.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_contour_fvm_q1_solution.png', dpi=200, bbox_inches='tight')

figc2, axc2 = plt.subplots(figsize=(8, 7))
cfc2 = axc2.contourf(X_q1, Y_q1, np.abs(E_q1), levels=40, cmap='magma')
figc2.colorbar(cfc2, ax=axc2, label='|u - u_exact|')
axc2.set_aspect('equal')
axc2.set_title('FVM Q1 absolute error at ' + str(finest_Nth) + 'x' + str(finest_Nr))
axc2.set_xlabel('x')
axc2.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_contour_fvm_q1_error.png', dpi=200, bbox_inches='tight')

# --- FVM P1 finest (unstructured triangular) ---
x_node, y_node, tri = mesh_data_tri[-1]
u_p1_finest = mesh_sol_fvm_p1[-1]
e_p1_finest = mesh_err_fvm_p1[-1]
triang = mtri.Triangulation(x_node, y_node, tri)

figc3, axc3 = plt.subplots(figsize=(8, 7))
cfc3 = axc3.tricontourf(triang, u_p1_finest, levels=40, cmap='viridis')
figc3.colorbar(cfc3, ax=axc3, label='u')
axc3.set_aspect('equal')
axc3.set_title('FVM P1 solution at h=' + str(target_h_tri[-1]) + ' (' + str(N_nodes_tri[-1]) + ' nodes)')
axc3.set_xlabel('x')
axc3.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_contour_fvm_p1_solution.png', dpi=200, bbox_inches='tight')

figc4, axc4 = plt.subplots(figsize=(8, 7))
cfc4 = axc4.tricontourf(triang, np.abs(e_p1_finest), levels=40, cmap='magma')
figc4.colorbar(cfc4, ax=axc4, label='|u - u_exact|')
axc4.set_aspect('equal')
axc4.set_title('FVM P1 absolute error at h=' + str(target_h_tri[-1]) + ' (' + str(N_nodes_tri[-1]) + ' nodes)')
axc4.set_xlabel('x')
axc4.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python_Project3_V2/p3v2_contour_fvm_p1_error.png', dpi=200, bbox_inches='tight')

plt.show()
