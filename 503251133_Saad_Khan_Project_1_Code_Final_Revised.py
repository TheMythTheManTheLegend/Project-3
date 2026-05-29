import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(script_dir, "Project_1_Figures")
os.makedirs(out_dir, exist_ok=True)

Mesh = [(81, 41), (161, 81), (321, 161)]                                # Three (Nth, Nr) meshes for convergence study

errors = np.zeros(len(Mesh))                                            # L2 error for each mesh
delta_r = np.zeros(len(Mesh))                                           # Radial spacing for each mesh
delta_theta = np.zeros(len(Mesh))                                       # Angular spacing for each mesh

for m, (Nth, Nr) in enumerate(Mesh):

    r   = np.linspace(1.0, 2.0, Nr)                                     # Radial grid from r=1 to r=2
    th  = np.linspace(0.0, 2.0 * np.pi, Nth, endpoint=False)            # Angular grid from 0 to 2*pi, periodic so no repeated endpoint
    d_r  = r[1] - r[0]                                                  # Radial spacing
    d_th = th[1] - th[0]                                                # Angular spacing
    N   = Nth * Nr                                                      # Total number of unknowns

    row_list = []                                                       # Row indices for sparse matrix entries
    col_list = []                                                       # Column indices for sparse matrix entries
    val_list = []                                                       # Values of sparse matrix entries
    b = np.zeros(N)                                                     # Right-hand side vector b in A*u = b

    for i in range(Nth):                                                # Loop over theta direction
        for j in range(Nr):                                             # Loop over radial direction
            k = i * Nr + j                                              # Map 2D index (i, j) to 1D row index k

            if j == 0:                                                  # Inner boundary at r = 1
                row_list += [k]                                         # Set row k to the identity equation: 1*u[k] = 0
                col_list += [k]                                         # Column is k itself (diagonal entry)
                val_list += [1.0]                                       # Coefficient is 1
                b[k] = 0.0                                              # u = 0 at the inner wall

            elif j == Nr - 1:                                           # Outer boundary at r = 2
                row_list += [k]                                         # Set row k to the identity equation: 1*u[k] = BC value
                col_list += [k]                                         # Column is k itself (diagonal entry)
                val_list += [1.0]                                       # Coefficient is 1
                b[k] = 1.5 * np.sin(th[i])                              # u = 1.5*sin(theta) at the outer wall

            else:                                                       # Interior point: apply 5-point Laplacian stencil in polar coordinates
                rj  = r[j]                                              # Radial position of this grid point
                aN  = (rj + d_r/2) / (rj * d_r**2)                      # Coefficient for the outward neighbour (j+1)
                aS  = (rj - d_r/2) / (rj * d_r**2)                      # Coefficient for the inward neighbour (j-1)
                aEW = 1.0 / (rj**2 * d_th**2)                           # Coefficient for both angular neighbours (i+1 and i-1)
                aC  = -(aN + aS + 2*aEW)                                # Centre coefficient, ensures row sums to zero

                if i + 1 == Nth:                                        # Periodic wrap: if i is the last theta index
                    i_right = 0                                         # then the right neighbour wraps to i=0
                else:                                                   # Otherwise
                    i_right = i + 1                                     # the right neighbour is simply i+1

                if i - 1 == -1:                                         # Periodic wrap: if i is the first theta index
                    i_left = Nth - 1                                    # then the left neighbour wraps to i=Nth-1
                else:                                                   # Otherwise
                    i_left = i - 1                                      # the left neighbour is simply i-1

                row_list += [k, k, k, k, k]                                             # Five entries in row k for the 5-point stencil
                col_list += [i*Nr + j+1, i*Nr + j-1, i_right*Nr + j, i_left*Nr + j, k]  # Columns: j+1, j-1, i+1, i-1, centre
                val_list += [aN, aS, aEW, aEW, aC]                                      # Corresponding stencil coefficients

    A  = sp.csc_matrix((val_list, (row_list, col_list)), shape=(N, N))  # Build the sparse matrix A in CSC format
    lu = spla.splu(A)                                                   # Compute the LU factorisation of A
    u  = lu.solve(b)                                                    # Solve A*u = b using the LU factors
    u  = u.reshape(Nth, Nr)                                             # Reshape the 1D solution back to the 2D (theta, r) grid

    u_exact = np.zeros((Nth, Nr))                                       # Array for the exact (analytical) solution
    for i in range(Nth):                                                # Loop over theta
        for j in range(Nr):                                             # Loop over r
            u_exact[i, j] = (r[j] - 1.0/r[j]) * np.sin(th[i])          # Exact solution: u = (r - 1/r)*sin(theta)

    diff  = u - u_exact                                                 # Difference between numerical and exact at every point
    error = np.linalg.norm(diff) / np.sqrt(N)                           # L2 error normalised by sqrt(N)

    errors[m]      = error                                              # Save L2 error for this mesh
    delta_r[m]     = d_r                                                # Save radial spacing for this mesh
    delta_theta[m] = d_th                                               # Save angular spacing for this mesh

for m in range(len(Mesh) - 1):
    rate_r  = np.log(errors[m] / errors[m+1]) / np.log(delta_r[m]  / delta_r[m+1])         # Convergence rate w.r.t. dr between mesh m and m+1
    rate_th = np.log(errors[m] / errors[m+1]) / np.log(delta_theta[m] / delta_theta[m+1])  # Convergence rate w.r.t. dth between mesh m and m+1

slope_r  = np.polyfit(np.log(delta_r),     np.log(errors), 1)[0]       # Overall convergence order w.r.t. dr from log-log fit
slope_th = np.polyfit(np.log(delta_theta), np.log(errors), 1)[0]       # Overall convergence order w.r.t. dth from log-log fit

# PART 2 

Mesh2 = [(81, 41), (161, 81), (321, 161)]                               # Three (Nth, Nr) meshes for convergence study

errors2  = np.zeros(len(Mesh2))                                         # L2 error for each mesh
delta_r2 = np.zeros(len(Mesh2))                                         # Radial spacing for each mesh
delta_theta2 = np.zeros(len(Mesh2))                                     # Angular spacing for each mesh

r_min2 = 1/41                                                           # Fixed inner radius for all meshes (same domain for all, avoids singularity at r=0)

for m, (Nth2, Nr2) in enumerate(Mesh2):

    r2   = np.linspace(r_min2, 1.0, Nr2)                                # Radial grid from r_min2 to r=1 (same domain for all meshes)
    dr2  = r2[1] - r2[0]                                                # Radial spacing = (1 - r_min2)/(Nr2 - 1)
    th2  = np.linspace(0.0, 2*np.pi, Nth2, endpoint=False)              # Angular grid from 0 to 2*pi, periodic
    dth2 = th2[1] - th2[0]                                              # Angular spacing
    N2   = Nth2 * Nr2                                                   # Total number of unknowns

    row_list2 = []                                                      # Row indices for sparse matrix entries
    col_list2 = []                                                      # Column indices for sparse matrix entries
    val_list2 = []                                                      # Values of sparse matrix entries
    b2 = np.zeros(N2)                                                   # Right-hand side vector b in A*u = b

    for i in range(Nth2):                                               # Loop over theta direction
        for j in range(Nr2):                                            # Loop over radial direction
            k = i * Nr2 + j                                             # Map 2D index (i, j) to 1D row index k

            if j == 0:                                                  # Inner boundary at r = dr2 (Dirichlet from analytical solution)
                row_list2 += [k]                                        # Set row k to the identity equation: 1*u[k] = BC value
                col_list2 += [k]                                        # Column is k itself (diagonal entry)
                val_list2 += [1.0]                                      # Coefficient is 1
                b2[k] = (r2[0] - 1.0/r2[0]) * np.sin(th2[i])            # u = (r - 1/r)*sin(theta) from analytical solution

            elif j == Nr2 - 1:                                          # Outer boundary at r = 1 (cylinder wall)
                row_list2 += [k]                                        # Set row k to the identity equation: 1*u[k] = 0
                col_list2 += [k]                                        # Column is k itself (diagonal entry)
                val_list2 += [1.0]                                      # Coefficient is 1
                b2[k] = 0.0                                             # u = 0 at the cylinder wall

            else:                                                       # Interior point: apply 5-point Laplacian stencil in polar coordinates
                rj  = r2[j]                                             # Radial position of this grid point
                aN  = (rj + dr2/2) / (rj * dr2**2)                      # Coefficient for the outward neighbour (j+1)
                aS  = (rj - dr2/2) / (rj * dr2**2)                      # Coefficient for the inward neighbour (j-1)
                aEW = 1.0 / (rj**2 * dth2**2)                           # Coefficient for both angular neighbours (i+1 and i-1)
                aC  = -(aN + aS + 2*aEW)                                # Centre coefficient, ensures row sums to zero

                if i + 1 == Nth2:                                       # Periodic wrap: if i is the last theta index
                    i_right = 0                                         # then the right neighbour wraps to i=0
                else:                                                   # Otherwise
                    i_right = i + 1                                     # the right neighbour is simply i+1

                if i - 1 == -1:                                         # Periodic wrap: if i is the first theta index
                    i_left = Nth2 - 1                                   # then the left neighbour wraps to i=Nth2-1
                else:                                                   # Otherwise
                    i_left = i - 1                                      # the left neighbour is simply i-1

                row_list2 += [k, k, k, k, k]                                                  # Five entries in row k for the 5-point stencil
                col_list2 += [i*Nr2 + j+1, i*Nr2 + j-1, i_right*Nr2 + j, i_left*Nr2 + j, k]   # Columns: j+1, j-1, i+1, i-1, centre
                val_list2 += [aN, aS, aEW, aEW, aC]                                           # Corresponding stencil coefficients

    A2      = sp.csc_matrix((val_list2, (row_list2, col_list2)), shape=(N2, N2))  # Build the sparse matrix A in CSC format
    lu2     = spla.splu(A2)                                                       # Compute the LU factorisation of A
    u2_num  = lu2.solve(b2)                                                       # Solve A*u = b using the LU factors
    u2_num  = u2_num.reshape(Nth2, Nr2)                                           # Reshape the 1D solution back to the 2D (theta, r) grid

    u2_exact = np.zeros((Nth2, Nr2))                                              # Array for the analytical solution inside the cylinder
    for i in range(Nth2):                                                         # Loop over theta
        for j in range(Nr2):                                                      # Loop over r
            u2_exact[i, j] = (r2[j] - 1.0/r2[j]) * np.sin(th2[i])                 # Analytical solution: u = (r - 1/r)*sin(theta)

    diff2  = u2_num - u2_exact                                                    # Difference between numerical and analytical
    error2 = np.linalg.norm(diff2) / np.sqrt(N2)                                  # L2 error normalised by sqrt(N2)

    errors2[m]       = error2                                          # Save L2 error for this mesh
    delta_r2[m]      = dr2                                             # Save radial spacing for this mesh
    delta_theta2[m]  = dth2                                            # Save angular spacing for this mesh

for m in range(len(Mesh2) - 1):
    rate_r  = np.log(errors2[m] / errors2[m+1]) / np.log(delta_r2[m]  / delta_r2[m+1])         # Convergence rate w.r.t. dr between mesh m and m+1
    rate_th = np.log(errors2[m] / errors2[m+1]) / np.log(delta_theta2[m] / delta_theta2[m+1])  # Convergence rate w.r.t. dth between mesh m and m+1

slope_r2  = np.polyfit(np.log(delta_r2),     np.log(errors2), 1)[0]   # Overall convergence order w.r.t. dr from log-log fit
slope_th2 = np.polyfit(np.log(delta_theta2), np.log(errors2), 1)[0]   # Overall convergence order w.r.t. dth from log-log fit


# PART 1

print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh)):
    mesh_str = f"{Mesh[m][0]} x {Mesh[m][1]}"
    dr_str   = f"{delta_r[m]:.6f}"
    dth_str  = f"{delta_theta[m]:.6f}"
    err_str  = f"{errors[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errors[m-1]  / errors[m])  / np.log(delta_r[m-1]     / delta_r[m])
        rate_th_val = np.log(errors[m-1]  / errors[m])  / np.log(delta_theta[m-1] / delta_theta[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")

print(f"  Overall Convergence Order (dr)     : {slope_r:.2f}")
print(f"  Overall Convergence Order (dtheta) : {slope_th:.2f}")

# PART 2

print("\n---Part 2---")
print(f"{'Mesh':<15} {'dr':<12} {'dtheta':<12} {'Error':<12} {'Rate_r':<10} {'Rate_th':<10}")
for m in range(len(Mesh2)):
    mesh_str = f"{Mesh2[m][0]} x {Mesh2[m][1]}"
    dr_str   = f"{delta_r2[m]:.6f}"
    dth_str  = f"{delta_theta2[m]:.6f}"
    err_str  = f"{errors2[m]:.4e}"
    if m == 0:
        rate_r_str  = "---"
        rate_th_str = "---"
    else:
        rate_r_val  = np.log(errors2[m-1] / errors2[m]) / np.log(delta_r2[m-1]     / delta_r2[m])
        rate_th_val = np.log(errors2[m-1] / errors2[m]) / np.log(delta_theta2[m-1] / delta_theta2[m])
        rate_r_str  = f"{rate_r_val:.2f}"
        rate_th_str = f"{rate_th_val:.2f}"
    print(f"{mesh_str:<15} {dr_str:<12} {dth_str:<12} {err_str:<12} {rate_r_str:<10} {rate_th_str:<10}")

print(f"  Overall Convergence Order (dr)     : {slope_r2:.2f}")
print(f"  Overall Convergence Order (dtheta) : {slope_th2:.2f}")

# PART 1

fig1 = plt.figure()
ax1 = fig1.add_subplot(1, 1, 1)
ax1.loglog(delta_r, errors, 'bo-', label='Numerical error', zorder=3)
for m in range(len(Mesh)):
    label_text = str(Mesh[m][0]) + "x" + str(Mesh[m][1])
    ax1.annotate(label_text, xy=(delta_r[m], errors[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax1.set_xlabel(r'$\Delta r$')
ax1.set_ylabel('Error')
ax1.set_title(r'Part 1 - Convergence vs $\Delta r$  (slope = ' + str(round(slope_r, 2)) + ')')
ax1.legend()
ax1.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'convergence_dr.png'), bbox_inches='tight')

fig2 = plt.figure()
ax2 = fig2.add_subplot(1, 1, 1)
ax2.loglog(delta_theta, errors, 'bs-', label='Numerical error', zorder=3)
for m in range(len(Mesh)):
    label_text = str(Mesh[m][0]) + "x" + str(Mesh[m][1])
    ax2.annotate(label_text, xy=(delta_theta[m], errors[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax2.set_xlabel(r'$\Delta \theta$')
ax2.set_ylabel('Error')
ax2.set_title(r'Part 1 - Convergence vs $\Delta \theta$  (slope = ' + str(round(slope_th, 2)) + ')')
ax2.legend()
ax2.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'convergence_dtheta.png'), bbox_inches='tight')

# PART 2

fig4 = plt.figure()
ax4 = fig4.add_subplot(1, 1, 1)
ax4.loglog(delta_r2, errors2, 'ro-', label='Numerical error', zorder=3)
for m in range(len(Mesh2)):
    label_text = str(Mesh2[m][0]) + "x" + str(Mesh2[m][1])
    ax4.annotate(label_text, xy=(delta_r2[m], errors2[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax4.set_xlabel(r'$\Delta r$')
ax4.set_ylabel('Error')
ax4.set_title(r'Part 2 - Convergence vs $\Delta r$  (slope = ' + str(round(slope_r2, 2)) + ')')
ax4.legend()
ax4.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'convergence_dr_part2.png'), bbox_inches='tight')

fig5 = plt.figure()
ax5 = fig5.add_subplot(1, 1, 1)
ax5.loglog(delta_theta2, errors2, 'rs-', label='Numerical error', zorder=3)
for m in range(len(Mesh2)):
    label_text = str(Mesh2[m][0]) + "x" + str(Mesh2[m][1])
    ax5.annotate(label_text, xy=(delta_theta2[m], errors2[m]),
                 xytext=(8, -14), textcoords='offset points', fontsize=9,
                 fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax5.set_xlabel(r'$\Delta \theta$')
ax5.set_ylabel('Error')
ax5.set_title(r'Part 2 - Convergence vs $\Delta \theta$  (slope = ' + str(round(slope_th2, 2)) + ')')
ax5.legend()
ax5.grid(True, which='both', alpha=0.15, zorder=0)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, 'convergence_dtheta_part2.png'), bbox_inches='tight')
plt.show()