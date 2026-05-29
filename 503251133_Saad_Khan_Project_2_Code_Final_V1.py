import os
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import gmsh
os.makedirs("Figures_Python", exist_ok=True)                                # Create output folder for all figures

Mesh1 = [(81, 41), (161, 81), (321, 161)]                                   # (Nth, Nr) meshes for Q1 solving

errors1      = np.zeros(len(Mesh1))                                         # L2 error for each mesh
delta_r1     = np.zeros(len(Mesh1))                                         # Radial spacing for each mesh
delta_theta1 = np.zeros(len(Mesh1))                                         # Angular spacing for each mesh

gp1 = np.array([-1.0/np.sqrt(3.0), 1.0/np.sqrt(3.0)])                       # 2-point Gauss-Legendre points on [-1, 1]
gw1 = np.array([1.0, 1.0])                                                  # 2-point Gauss-Legendre weights

for m, (Nth, Nr) in enumerate(Mesh1):

    th  = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)                  # Angular grid (periodic, no repeated endpoint)
    r   = np.linspace(1.0, 2.0, Nr)                                         # Radial grid from r=1 to r=2
    dth = 2.0*np.pi / Nth                                                   # Angular spacing
    dr  = (2.0 - 1.0) / (Nr - 1)                                            # Radial spacing
    N   = Nth * Nr                                                          # Total number of nodes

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
        else:                                                               # Otherwise
            i_next = i + 1                                                  # the next column is simply i+1
        for j in range(Nr - 1):                                             # Loop over radial direction of elements
            nec[e, 0] = i*Nr + j                                            # Local node 0 at (xi=-1, eta=-1)
            nec[e, 1] = i_next*Nr + j                                       # Local node 1 at (xi=+1, eta=-1)
            nec[e, 2] = i_next*Nr + (j+1)                                   # Local node 2 at (xi=+1, eta=+1)
            nec[e, 3] = i*Nr + (j+1)                                        # Local node 3 at (xi=-1, eta=+1)
            e += 1                                                          # Advance element counter

    row_list = []                                                           # Row indices for sparse matrix entries
    col_list = []                                                           # Column indices for sparse matrix entries
    val_list = []                                                           # Values of sparse matrix entries
    b = np.zeros(N)                                                         # Right-hand side vector b in A*u = b

    for e in range(Ne):                                                     # Loop over all Q1 elements
        nodes = nec[e]                                                      # Global node indices of this element
        xe = x_node[nodes]                                                  # x-coords of the 4 element nodes
        ye = y_node[nodes]                                                  # y-coords of the 4 element nodes
        Ke = np.zeros((4, 4))                                               # Local 4x4 element stiffness matrix

        for ig in range(2):                                                 # Loop over xi-direction Gauss points
            for jg in range(2):                                             # Loop over eta-direction Gauss points
                xi  = gp1[ig]                                               # xi coordinate of current Gauss point
                eta = gp1[jg]                                               # eta coordinate of current Gauss point
                wq  = gw1[ig] * gw1[jg]                                     # 2D Gauss weight (product of 1D weights)

                dN_dxi  = 0.25 * np.array([-(1-eta),  (1-eta), (1+eta), -(1+eta)])  # dN/dxi for the 4 Q1 shape functions
                dN_deta = 0.25 * np.array([-(1-xi),  -(1+xi),  (1+xi),  (1-xi)])    # dN/deta for the 4 Q1 shape functions

                J11 = np.sum(dN_dxi  * xe)                                  # Jacobian entry dx/dxi
                J12 = np.sum(dN_dxi  * ye)                                  # Jacobian entry dy/dxi
                J21 = np.sum(dN_deta * xe)                                  # Jacobian entry dx/deta
                J22 = np.sum(dN_deta * ye)                                  # Jacobian entry dy/deta
                detJ = J11*J22 - J12*J21                                    # Determinant of the Jacobian

                dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ                  # Shape function derivatives w.r.t. x
                dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ                  # Shape function derivatives w.r.t. y

                Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * detJ * wq  # Add Laplacian contribution at this Gauss point

        for a in range(4):                                                  # Scatter local rows into global lists
            for c in range(4):                                              # Scatter local cols into global lists
                row_list.append(nodes[a])                                   # Global row = global index of local row a
                col_list.append(nodes[c])                                   # Global col = global index of local col c
                val_list.append(Ke[a, c])                                   # Local stiffness value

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
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])              # Diagonal entry = 1 (so equation becomes u_k = b_k)

    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))         # Build the sparse matrix A in CSC format
    lu = spla.splu(A)                                                       # Compute the LU factorisation of A
    u  = lu.solve(b)                                                        # Solve A*u = b using the LU factors
    u  = u.reshape(Nth, Nr)                                                 # Reshape the 1D solution to the 2D (theta, r) grid

    u_exact = np.zeros((Nth, Nr))                                           # Array for the analytical solution
    for i in range(Nth):                                                    # Loop over theta
        for j in range(Nr):                                                 # Loop over r
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])               # Exact: u = (r - 1/r)*sin(theta)

    diff  = u - u_exact                                                     # Pointwise difference between numerical and exact
    error = np.linalg.norm(diff) / np.sqrt(N)                               # L2 error normalised by sqrt(N)

    errors1[m]      = error                                                 # Save error for this mesh
    delta_r1[m]     = dr                                                    # Save dr for this mesh
    delta_theta1[m] = dth                                                   # Save dtheta for this mesh

slope_r1  = np.polyfit(np.log(delta_r1),     np.log(errors1), 1)[0]         # Overall convergence order w.r.t. dr
slope_th1 = np.polyfit(np.log(delta_theta1), np.log(errors1), 1)[0]         # Overall convergence order w.r.t. dtheta

MeshFD = [(81, 41), (161, 81), (321, 161)]                                  # Same grids as error convergence study

errorsFD      = np.zeros(len(MeshFD))                                       # L2 error for each mesh
delta_rFD     = np.zeros(len(MeshFD))                                       # Radial spacing for each mesh
delta_thetaFD = np.zeros(len(MeshFD))                                       # Angular spacing for each mesh

for m, (Nth, Nr) in enumerate(MeshFD):

    r   = np.linspace(1.0, 2.0, Nr)                                        # Radial grid from r=1 to r=2
    th  = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)                 # Angular grid (periodic, no repeated endpoint)
    d_r  = r[1] - r[0]                                                     # Radial spacing
    d_th = th[1] - th[0]                                                   # Angular spacing
    N    = Nth * Nr                                                        # Total number of unknowns

    row_list = []                                                          # Row indices for sparse matrix entries
    col_list = []                                                          # Column indices for sparse matrix entries
    val_list = []                                                          # Values of sparse matrix entries
    b = np.zeros(N)                                                        # Right-hand side vector b in A*u = b

    for i in range(Nth):                                                   # Loop over theta direction
        for j in range(Nr):                                                # Loop over radial direction
            k = i*Nr + j                                                   # Map (i, j) to 1D row index k

            if j == 0:                                                     # Inner boundary at r = 1
                row_list += [k]                                            # Identity equation: u[k] = 0
                col_list += [k]
                val_list += [1.0]
                b[k] = 0.0                                                 # u = 0 at the inner wall

            elif j == Nr - 1:                                              # Outer boundary at r = 2
                row_list += [k]                                            # Identity equation: u[k] = BC
                col_list += [k]
                val_list += [1.0]
                b[k] = 1.5 * np.sin(th[i])                                 # u = 1.5*sin(theta) at the outer wall

            else:                                                          # Interior: 5-point Laplacian in polar coordinates
                rj  = r[j]                                                 # Radial position
                aN  = (rj + d_r/2) / (rj * d_r**2)                         # Coefficient for outward neighbour (j+1)
                aS  = (rj - d_r/2) / (rj * d_r**2)                         # Coefficient for inward neighbour (j-1)
                aEW = 1.0 / (rj**2 * d_th**2)                              # Coefficient for both angular neighbours
                aC  = -(aN + aS + 2*aEW)                                   # Centre coefficient

                if i + 1 == Nth:                                           # Periodic wrap right
                    i_right = 0
                else:
                    i_right = i + 1

                if i - 1 == -1:                                            # Periodic wrap left
                    i_left = Nth - 1
                else:
                    i_left = i - 1

                row_list += [k, k, k, k, k]                                                           # 5-point stencil
                col_list += [i*Nr + j+1, i*Nr + j-1, i_right*Nr + j, i_left*Nr + j, k]
                val_list += [aN, aS, aEW, aEW, aC]

    A  = sp.csc_matrix((val_list, (row_list, col_list)), shape=(N, N))     # Build sparse matrix
    lu = spla.splu(A)                                                      # LU factorisation
    u  = lu.solve(b)                                                       # Solve A*u = b
    u  = u.reshape(Nth, Nr)                                                # Reshape to 2D

    u_exact = np.zeros((Nth, Nr))                                          # Analytical solution
    for i in range(Nth):
        for j in range(Nr):
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])

    diff  = u - u_exact                                                    # Pointwise difference
    error = np.linalg.norm(diff) / np.sqrt(N)                              # L2 error normalised by sqrt(N)

    errorsFD[m]      = error                                               # Save error
    delta_rFD[m]     = d_r                                                 # Save dr
    delta_thetaFD[m] = d_th                                                # Save dtheta

slope_rFD  = np.polyfit(np.log(delta_rFD),     np.log(errorsFD), 1)[0]     # Convergence order w.r.t. dr
slope_thFD = np.polyfit(np.log(delta_thetaFD), np.log(errorsFD), 1)[0]     # Convergence order w.r.t. dtheta

# Q2

target_h = [0.056750, 0.027950, 0.013940]                                  # h values to match structured FEM element counts

errors2    = np.zeros(len(target_h))                                        # error for each mesh
h2         = np.zeros(len(target_h))                                        # Mean element edge length per mesh
N_nodes2   = np.zeros(len(target_h), dtype=int)                             # Total node count per mesh
N_elems2   = np.zeros(len(target_h), dtype=int)                             # Total element count per mesh
mesh_data2 = []                                                             

gp2 = np.array([-np.sqrt(3.0/5.0), 0.0, np.sqrt(3.0/5.0)])                  # 3-point Gauss-Legendre points on [-1, 1]
gw2 = np.array([5.0/9.0, 8.0/9.0, 5.0/9.0])                                 # 3-point Gauss-Legendre weights

gmsh.initialize()                                                           # Start Gmsh 
gmsh.option.setNumber("General.Terminal", 0)                               

for m, h_target in enumerate(target_h):

    gmsh.clear()                                                            
    gmsh.model.add("annulus_" + str(m))                                     
    outer = gmsh.model.occ.addDisk(0, 0, 0, 2.0, 2.0)                       # Outer disk of radius 2
    inner = gmsh.model.occ.addDisk(0, 0, 0, 1.0, 1.0)                       # Inner disk of radius 1
    gmsh.model.occ.cut([(2, outer)], [(2, inner)])                          # Annulus = outer disk minus inner disk
    gmsh.model.occ.synchronize()                                            

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h_target)         # Target minimum element size
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h_target)         # Target maximum element size
    gmsh.option.setNumber("Mesh.RecombineAll", 1)                           # Recombine triangles into quadrilaterals
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)                 # Full-quad recombination
    gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)                   # Keep the requested element size scale
    gmsh.option.setNumber("Mesh.ElementOrder", 2)                           # Quadratic shape functions 
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)                  # Use full 9-node  
    gmsh.option.setNumber("Mesh.Algorithm", 8)                              
    gmsh.model.mesh.generate(2)                                             # Generate the 2D mesh

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()                  # Get node tags and coordinates from Gmsh
    node_coords = node_coords.reshape(-1, 3)                                # Reshape to (N, 3) where N(number of nodes)
    N = len(node_tags)                                                      # Total number of nodes
    tag_to_idx = {}                                                         
    for i in range(N):                                                      
        tag_to_idx[int(node_tags[i])] = i                                   
    x_node = node_coords[:, 0].copy()                                       # Physical x-coordinates of nodes
    y_node = node_coords[:, 1].copy()                                       # Physical y-coordinates of nodes

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2)  
    nec_list = []                                                           # accumulate element connectivity 
    unsupported_2d = []                                                     
    for t, tags, nds in zip(elem_types, elem_tags, elem_node_tags):         # Loop over all 2D element types in the Gmsh mesh
        if t == 10:                                                         # 9 node quadrilateral element type in Gmsh
            arr = np.array(nds, dtype=int).reshape(-1, 9)                   
            for row in arr:                                                 
                local_nodes = []                                            # Convert tags to 0-indexed node indices
                for tag in row:
                    local_nodes.append(tag_to_idx[int(tag)])                # append to local_nodes list
                nec_list.append(local_nodes)
        elif len(tags) > 0:
            unsupported_2d.append((int(t), len(tags)))
    nec = np.array(nec_list, dtype=int)                                     # Connectivity
    Ne = len(nec)                                                           # Total number of Q2 elements

    if unsupported_2d:
        raise RuntimeError(f"Gmsh generated unsupported 2D element types {unsupported_2d}; this solver expects only 9-node Q2 quads.")
    if Ne == 0:
        raise RuntimeError("Gmsh did not generate any 9-node Q2 quadrilateral elements.")

    row_list = []                                                           # Row indices for sparse matrix entries
    col_list = []                                                           # Column indices for sparse matrix entries
    val_list = []                                                           # Values of sparse matrix entries
    b = np.zeros(N)                                                         # Right-hand side vector

    for e in range(Ne):                                                     # Loop over all Q2 elements
        nodes = nec[e]                                                      # Global node indices of this element
        xe = x_node[nodes]                                                  # x-coords of the 9 element nodes
        ye = y_node[nodes]                                                  # y-coords of the 9 element nodes
        Ke = np.zeros((9, 9))                                               # Local 9x9 element stiffness matrix

        for ig in range(3):                                                 # Loop over xi-direction Gauss points
            for jg in range(3):                                             # Loop over eta-direction Gauss points
                xi  = gp2[ig]                                               # xi coordinate
                eta = gp2[jg]                                               # eta coordinate
                wq  = gw2[ig] * gw2[jg]                                     # 2D Gauss weight

                Lm_xi = 0.5*xi*(xi - 1.0)                                   # 1D quadratic basis at xi=-1
                dLm_xi = xi - 0.5                                           # its derivative
                L0_xi = 1.0 - xi*xi                                         # 1D quadratic basis at xi=0
                dL0_xi = -2.0*xi                                            # its derivative
                Lp_xi = 0.5*xi*(xi + 1.0)                                   # 1D quadratic basis at xi=+1
                dLp_xi = xi + 0.5                                           # its derivative
                Lm_et = 0.5*eta*(eta - 1.0)                                 # 1D quadratic basis at eta=-1
                dLm_et = eta - 0.5                                          # its derivative
                L0_et = 1.0 - eta*eta                                       # 1D quadratic basis at eta=0
                dL0_et = -2.0*eta                                           # its derivative
                Lp_et = 0.5*eta*(eta + 1.0)                                 # 1D quadratic basis at eta=+1
                dLp_et = eta + 0.5                                          # its derivative

                dN_dxi = np.array([                                         # dN/dxi
                    dLm_xi*Lm_et, dLp_xi*Lm_et, dLp_xi*Lp_et, dLm_xi*Lp_et, # Corners: nodes 1..4
                    dL0_xi*Lm_et, dLp_xi*L0_et, dL0_xi*Lp_et, dLm_xi*L0_et, # Edge mids: nodes 5..8
                    dL0_xi*L0_et,                                           # Centre: node 9
                ])
                dN_deta = np.array([                                        # dN/deta in the same order
                    Lm_xi*dLm_et, Lp_xi*dLm_et, Lp_xi*dLp_et, Lm_xi*dLp_et, # Corners: nodes 1..4
                    L0_xi*dLm_et, Lp_xi*dL0_et, L0_xi*dLp_et, Lm_xi*dL0_et, # Edge mids: nodes 5..8
                    L0_xi*dL0_et,                                           # Centre: node 9
                ])

                J11 = np.sum(dN_dxi  * xe)                                  # Jacobian dx/dxi
                J12 = np.sum(dN_dxi  * ye)                                  # Jacobian dy/dxi
                J21 = np.sum(dN_deta * xe)                                  # Jacobian dx/deta
                J22 = np.sum(dN_deta * ye)                                  # Jacobian dy/deta
                detJ = J11*J22 - J12*J21                                    # Determinant of the Jacobian

                dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ                  # Derivatives w.r.t. x
                dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ                  # Derivatives w.r.t. y

                Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * abs(detJ) * wq  # absolute vlaue of jacobian determinant

        for a in range(9):                                                  
            for c in range(9):                                              
                row_list.append(nodes[a])                                   # global row index
                col_list.append(nodes[c])                                   # global column index
                val_list.append(Ke[a, c])                                   # Local stiffness value

    r_at_node  = np.sqrt(x_node**2 + y_node**2)                             # r = sqrt(x^2 + y^2) at every node
    th_at_node = np.arctan2(y_node, x_node)                                 # theta at every node, in (-pi, pi]
    tol = 1e-6                                                              # Tolerance for boundary detection
    on_inner = np.abs(r_at_node - 1.0) < tol                                # Inner-boundary nodes: r = 1
    on_outer = np.abs(r_at_node - 2.0) < tol                                # Outer-boundary nodes: r = 2

    dirichlet = np.zeros(N, dtype=bool)                                     # Initialize Dirichlet nodes
    for k in range(N):                                                      # Loop over all nodes to set Dirichlet condition
        if on_inner[k]:                                                     # If node k is on the inner boundary
            dirichlet[k] = True                                             # Set as Dirichlet node
            b[k] = 0.0                                                      # u = 0 at the inner cylinder
        elif on_outer[k]:                                                   # If node k is on the outer boundary
            dirichlet[k] = True                                             # Set as Dirichlet node
            b[k] = 1.5 * np.sin(th_at_node[k])                              # u = 1.5*sin(theta) at the outer wall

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
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])              # Diagonal value 1

    A  = sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))         # Build the sparse matrix A in CSC format
    lu = spla.splu(A)                                                       # Compute the LU factorisation of A
    u  = lu.solve(b)                                                        # Solve A*u = b (numerical solution at every node)

    u_exact = np.zeros(N)                                                   # Analytical solution at every node
    for k in range(N):
        u_exact[k] = (r_at_node[k] - 1.0/r_at_node[k]) * np.sin(th_at_node[k]) # Exact: u = (r - 1/r)*sin(theta) at every node

    error = np.linalg.norm(u - u_exact) / np.sqrt(N)                        # L2 error normalised by sqrt(N)

    edge_lens = []                                                          # Collect lengths of all element edges (corner-to-corner)
    for e in range(Ne):
        nds = nec[e]
        for (a, c) in [(0, 1), (1, 2), (2, 3), (3, 0)]:                     # Four edges of the quadrilateral element
            dx = x_node[nds[a]] - x_node[nds[c]]                            # dx between the two nodes of the edge
            dy = y_node[nds[a]] - y_node[nds[c]]                            # dy between the two nodes of the edge
            edge_lens.append(np.sqrt(dx*dx + dy*dy))                        # Length of this edge
    h_mean = float(np.mean(edge_lens))                                      # Mean element edge length (effective h)

    errors2[m]   = error                                                    # Save L2 error for this mesh
    h2[m]        = h_mean                                                   # Save mean element size
    N_nodes2[m]  = N                                                        # Save node count
    N_elems2[m]  = Ne                                                       # Save element count
    mesh_data2.append((x_node, y_node, nec))                                # Cache mesh for the visualization step

gmsh.finalize()                                                             # End Gmsh

slope_h2 = np.polyfit(np.log(h2), np.log(errors2), 1)[0]                    # Overall convergence order

print("=== Part 1: Q1 FEM (81x41, 161x81, 321x161) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh1)):
    mesh_str = str(Mesh1[m][0]) + " x " + str(Mesh1[m][1])
    dr_str   = f"{delta_r1[m]:.6f}"
    dth_str  = f"{delta_theta1[m]:.6f}"
    err_str  = f"{errors1[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errors1[m-1]/errors1[m]) / np.log(delta_r1[m-1]    /delta_r1[m])
        rate_th_val = np.log(errors1[m-1]/errors1[m]) / np.log(delta_theta1[m-1]/delta_theta1[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")
print(f"  Overall convergence order (dr)     : {slope_r1:.2f}")
print(f"  Overall convergence order (dtheta) : {slope_th1:.2f}")

print("\n=== Finite Difference Method (2nd-order central, polar coords, 81x41, 161x81, 321x161) ===")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(MeshFD)):
    mesh_str = str(MeshFD[m][0]) + " x " + str(MeshFD[m][1])
    dr_str   = f"{delta_rFD[m]:.6f}"
    dth_str  = f"{delta_thetaFD[m]:.6f}"
    err_str  = f"{errorsFD[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errorsFD[m-1]/errorsFD[m]) / np.log(delta_rFD[m-1]    /delta_rFD[m])
        rate_th_val = np.log(errorsFD[m-1]/errorsFD[m]) / np.log(delta_thetaFD[m-1]/delta_thetaFD[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")
print(f"  Overall convergence order (dr)     : {slope_rFD:.2f}")
print(f"  Overall convergence order (dtheta) : {slope_thFD:.2f}")

print("\n=== Part 2: Q2 FEM, 3-point Gauss quadrature (Unstructured Gmsh) ===")
print(f"{'Nodes':<10} {'Elements':<10} {'h_mean':<12} {'Error':<12} {'Rate_h':<10}")
for m in range(len(target_h)):
    err_str = f"{errors2[m]:.4e}"
    h_str   = f"{h2[m]:.6f}"
    if m == 0:
        rate_h_str = "---"
    else:
        rate_h_val = np.log(errors2[m-1]/errors2[m]) / np.log(h2[m-1]/h2[m])
        rate_h_str = f"{rate_h_val:.2f}"
    print(f"{N_nodes2[m]:<10} {N_elems2[m]:<10} {h_str:<12} {err_str:<12} {rate_h_str:<10}")
print(f"  Overall convergence order (h) : {slope_h2:.2f}")

fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)
ax1.loglog(delta_r1, errors1, 'bo-', label='Q1 FEM', zorder=3)
c_ref = errors1[0] / delta_r1[0]**2                                         # Reference line anchor for O(h^2)
ax1.loglog(delta_r1, c_ref * delta_r1**2, 'k--', alpha=0.4, label=r'$O(\Delta r^2)$')
for m in range(len(Mesh1)):
    label_text = str(Mesh1[m][0]) + "x" + str(Mesh1[m][1])
    ax1.annotate(label_text, xy=(delta_r1[m], errors1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax1.set_xlabel(r'$\Delta r$')
ax1.set_ylabel('Error')
ax1.set_title(r'Q1 FEM - Convergence vs $\Delta r$  (slope = ' + str(round(slope_r1, 2)) + ')')
ax1.legend()
ax1.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_q1_solve_convergence_dr.png', bbox_inches='tight')

fig2 = plt.figure()
ax2 = fig2.add_subplot(1, 1, 1)
ax2.loglog(delta_r1, errors1, 'bo-', label='Q1 FEM (slope = ' + str(round(slope_r1, 2)) + ')', zorder=3)
ax2.loglog(delta_rFD, errorsFD, 'rs-', label='FDM   (slope = '  + str(round(slope_rFD, 2))  + ')', zorder=3)
c_ref2 = errors1[0] / delta_r1[0]**2
ax2.loglog(delta_r1, c_ref2 * delta_r1**2, 'k--', alpha=0.4, label=r'$O(\Delta r^2)$')
for m in range(len(Mesh1)):
    label_text = str(Mesh1[m][0]) + "x" + str(Mesh1[m][1])
    ax2.annotate(label_text, xy=(delta_r1[m], errors1[m]),
                 xytext=(8, 8), textcoords='offset points', fontsize=8, color='blue',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
    ax2.annotate(label_text, xy=(delta_rFD[m], errorsFD[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=8, color='red',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax2.set_xlabel(r'$\Delta r$')
ax2.set_ylabel('Error')
ax2.set_title(r'Q1 FEM vs FDM - Convergence vs $\Delta r$')
ax2.legend()
ax2.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_q1_vs_fdm_convergence_dr.png', bbox_inches='tight')

fig3 = plt.figure()
ax3 = fig3.add_subplot(1, 1, 1)
ax3.loglog(h2, errors2, 'ro-', label='Unstructured FEM', zorder=3)
c_ref3 = errors2[0] / h2[0]**3
ax3.loglog(h2, c_ref3 * h2**3, 'k--', alpha=0.4, label=r'$O(h^3)$')
for m in range(len(target_h)):
    label_text = "h=" + str(target_h[m])
    ax3.annotate(label_text, xy=(h2[m], errors2[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax3.set_xlabel(r'$h_{mean}$')
ax3.set_ylabel('Error')
ax3.set_title(r'Unstructured FEM - Convergence vs $h_{mean}$  (slope = ' + str(round(slope_h2, 2)) + ')')
ax3.legend(loc='upper left')
ax3.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_q2_convergence_h.png', bbox_inches='tight')

fig4 = plt.figure()
ax4 = fig4.add_subplot(1, 1, 1)
ax4.loglog(delta_r1,  errors1,  'bo-', label='Structured FEM   (slope = ' + str(round(slope_r1,  2)) + ')', zorder=3)
ax4.loglog(delta_rFD, errorsFD, 'rs-', label='FDM              (slope = ' + str(round(slope_rFD, 2)) + ')', zorder=3)
ax4.loglog(h2,        errors2,  'g^-', label='Unstructured FEM (slope = ' + str(round(slope_h2,  2)) + ')', zorder=3)
ax4.set_xlabel(r'$h$ (mesh size)')
ax4.set_ylabel('Error')
ax4.set_title('Convergence Comparison: Structured FEM vs FDM vs Unstructured FEM')
ax4.legend(loc='upper left')
ax4.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_combined_convergence.png', bbox_inches='tight')

fig7 = plt.figure()
ax7 = fig7.add_subplot(1, 1, 1)
ax7.loglog(delta_theta1, errors1, 'bo-', label='Q1 FEM', zorder=3)
c_ref7 = errors1[0] / delta_theta1[0]**2
ax7.loglog(delta_theta1, c_ref7 * delta_theta1**2, 'k--', alpha=0.4, label=r'$O(\Delta\theta^2)$')
for m in range(len(Mesh1)):
    label_text = str(Mesh1[m][0]) + "x" + str(Mesh1[m][1])
    ax7.annotate(label_text, xy=(delta_theta1[m], errors1[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax7.set_xlabel(r'$\Delta\theta$')
ax7.set_ylabel('Error')
ax7.set_title(r'Q1 FEM - Convergence vs $\Delta\theta$  (slope = ' + str(round(slope_th1, 2)) + ')')
ax7.legend()
ax7.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_q1_convergence_dtheta.png', bbox_inches='tight')

fig8 = plt.figure()
ax8 = fig8.add_subplot(1, 1, 1)
ax8.loglog(delta_theta1,  errors1,   'bo-', label='Q1 FEM (slope = ' + str(round(slope_th1,  2)) + ')', zorder=3)
ax8.loglog(delta_thetaFD, errorsFD,  'rs-', label='FDM   (slope = ' + str(round(slope_thFD, 2)) + ')', zorder=3)
c_ref8 = errors1[0] / delta_theta1[0]**2
ax8.loglog(delta_theta1, c_ref8 * delta_theta1**2, 'k--', alpha=0.4, label=r'$O(\Delta\theta^2)$')
for m in range(len(Mesh1)):
    label_text = str(Mesh1[m][0]) + "x" + str(Mesh1[m][1])
    ax8.annotate(label_text, xy=(delta_theta1[m], errors1[m]),
                 xytext=(8, 8), textcoords='offset points', fontsize=8, color='blue',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
    ax8.annotate(label_text, xy=(delta_thetaFD[m], errorsFD[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=8, color='red',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax8.set_xlabel(r'$\Delta\theta$')
ax8.set_ylabel('Error')
ax8.set_title(r'Q1 FEM vs FDM - Convergence vs $\Delta\theta$')
ax8.legend()
ax8.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_q1_vs_fdm_convergence_dtheta.png', bbox_inches='tight')

fig9 = plt.figure()
ax9 = fig9.add_subplot(1, 1, 1)
ax9.loglog(h2, errors2, 'ro-', label='Q2 FEM', zorder=3)
c_ref9 = errors2[0] / h2[0]**3
ax9.loglog(h2, c_ref9 * h2**3, 'k--', alpha=0.4, label=r'$O(h^3)$')
for m in range(len(target_h)):
    label_text = "h=" + str(target_h[m])
    ax9.annotate(label_text, xy=(h2[m], errors2[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax9.set_xlabel(r'$h_{mean}$')
ax9.set_ylabel('Error')
ax9.set_title(r'Q2 FEM - Convergence vs $h_{mean}$  (slope = ' + str(round(slope_h2, 2)) + ')')
ax9.legend()
ax9.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_q2_convergence_dtheta.png', bbox_inches='tight')

fig10 = plt.figure()
ax10 = fig10.add_subplot(1, 1, 1)
ax10.loglog(delta_theta1,  errors1,  'bo-', label='Q1 FEM (slope = ' + str(round(slope_th1,  2)) + ')', zorder=3)
ax10.loglog(delta_thetaFD, errorsFD, 'rs-', label='FDM   (slope = ' + str(round(slope_thFD, 2)) + ')', zorder=3)
ax10.loglog(h2,            errors2,  'g^-', label=r'Q2 FEM (slope = ' + str(round(slope_h2,   2)) + r', $h_{mean}$)', zorder=3)
ax10.set_xlabel(r'$\Delta\theta$  /  $h_{mean}$ (Q2)')
ax10.set_ylabel('Error')
ax10.set_title(r'Convergence vs $\Delta\theta$: Q1 FEM vs FDM vs Q2 FEM')
ax10.legend()
ax10.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig('Figures_Python/p2_combined_convergence_dtheta.png', bbox_inches='tight')

fig5, axes5 = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx, (Nth, Nr) in enumerate(Mesh1):
    th = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    r  = np.linspace(1.0, 2.0, Nr)

    Xg = np.zeros((Nth + 1, Nr))                                            
    Yg = np.zeros((Nth + 1, Nr))
    for i in range(Nth):
        for j in range(Nr):
            Xg[i, j] = r[j] * np.cos(th[i])
            Yg[i, j] = r[j] * np.sin(th[i])
    Xg[Nth, :] = Xg[0, :]                                                   
    Yg[Nth, :] = Yg[0, :]

    ax = axes5[idx]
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
    ax.set_title('Q1 mesh: ' + str(Nth) + 'x' + str(Nr) + '  (' + str(Nth*(Nr-1)) + ' elements)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python/p2_q1_meshes.png', dpi=200, bbox_inches='tight')

fig6, axes6 = plt.subplots(1, 3, figsize=(19.2, 6.4))
for idx in range(len(target_h)):
    x_node, y_node, nec = mesh_data2[idx]
    ax = axes6[idx]

    if idx == 0:
        lw_elem = 0.8
    elif idx == 1:
        lw_elem = 0.5
    else:
        lw_elem = 0.3

    edges = []
    for e in range(len(nec)):
        nds = nec[e]
        pts = [(x_node[nds[0]], y_node[nds[0]]), (x_node[nds[4]], y_node[nds[4]]),
               (x_node[nds[1]], y_node[nds[1]]), (x_node[nds[5]], y_node[nds[5]]),
               (x_node[nds[2]], y_node[nds[2]]), (x_node[nds[6]], y_node[nds[6]]),
               (x_node[nds[3]], y_node[nds[3]]), (x_node[nds[7]], y_node[nds[7]]),
               (x_node[nds[0]], y_node[nds[0]])]
        edges.append(pts)

    lc = LineCollection(edges, colors='b', linewidths=lw_elem)
    ax.add_collection(lc)
    ax.autoscale()

    ax.set_aspect('equal')
    ax.set_title('Q2: h=' + str(target_h[idx]) + ' (' + str(len(nec)) + ' elems)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
plt.tight_layout()
plt.savefig('Figures_Python/p2_q2_meshes.png', dpi=200, bbox_inches='tight')

# --- Individual 4K Q1 mesh plots ---
for idx, (Nth, Nr) in enumerate(Mesh1):
    th = np.linspace(0.0, 2.0*np.pi, Nth, endpoint=False)
    r  = np.linspace(1.0, 2.0, Nr)
    Xg = np.zeros((Nth + 1, Nr))
    Yg = np.zeros((Nth + 1, Nr))
    for i in range(Nth):
        for j in range(Nr):
            Xg[i, j] = r[j] * np.cos(th[i])
            Yg[i, j] = r[j] * np.sin(th[i])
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
    ax.set_title('Q1 mesh: ' + str(Nth) + 'x' + str(Nr) + '  (' + str(Nth*(Nr-1)) + ' elements)', fontsize=20)
    ax.set_xlabel('x', fontsize=16)
    ax.set_ylabel('y', fontsize=16)
    plt.tight_layout()
    plt.savefig('Figures_Python/p2_q1_mesh_' + str(Nth) + 'x' + str(Nr) + '.png', dpi=200, bbox_inches='tight')
    plt.close()

# --- Individual 4K Q2 mesh plots ---
for idx in range(len(target_h)):
    x_node, y_node, nec = mesh_data2[idx]
    lw_elem = [0.8, 0.5, 0.3][idx]

    edges = []
    for e in range(len(nec)):
        nds = nec[e]
        pts = [(x_node[nds[0]], y_node[nds[0]]), (x_node[nds[4]], y_node[nds[4]]),
               (x_node[nds[1]], y_node[nds[1]]), (x_node[nds[5]], y_node[nds[5]]),
               (x_node[nds[2]], y_node[nds[2]]), (x_node[nds[6]], y_node[nds[6]]),
               (x_node[nds[3]], y_node[nds[3]]), (x_node[nds[7]], y_node[nds[7]]),
               (x_node[nds[0]], y_node[nds[0]])]
        edges.append(pts)

    fig, ax = plt.subplots(figsize=(19.2, 19.2))
    lc = LineCollection(edges, colors='b', linewidths=lw_elem)
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect('equal')
    ax.set_title('Q2: h=' + str(target_h[idx]) + ' (' + str(len(nec)) + ' elems)', fontsize=20)
    ax.set_xlabel('x', fontsize=16)
    ax.set_ylabel('y', fontsize=16)
    plt.tight_layout()
    plt.savefig('Figures_Python/p2_q2_mesh_h' + str(target_h[idx]) + '.png', dpi=200, bbox_inches='tight')
    plt.close()

plt.show()
