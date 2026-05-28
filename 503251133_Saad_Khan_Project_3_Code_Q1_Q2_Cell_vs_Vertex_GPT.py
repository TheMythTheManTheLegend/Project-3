import os
from collections import defaultdict

import gmsh
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ============================================================
# Project 3 full solver:
#   Part 1 / Q1: quadrilateral FVM on structured annular meshes
#   Part 2 / P1: triangular FVM on unstructured annular meshes
#
# Both FVM locations are compared:
#   1. Vertex-centered median-dual FVM
#      Dual faces are built from edge midpoints to element centroids.
#   2. Cell-centered FVM
#      Unknowns are stored at cell centers and fluxes cross cell faces.
# ============================================================

R_IN = 1.0
R_OUT = 2.0
STRUCTURED_MESHES = [(81, 41), (161, 81), (321, 161)]
TRI_TARGET_H = [0.057, 0.028, 0.014]
OUT_DIR = "Figures_Python_Project3_Cell_vs_Vertex"
os.makedirs(OUT_DIR, exist_ok=True)


def u_exact_rt(r, theta):
    return (r - 1.0 / r) * np.sin(theta)


def u_exact_xy(x, y):
    r = np.sqrt(x * x + y * y)
    theta = np.arctan2(y, x)
    return u_exact_rt(r, theta)


def pair_rates(errors, h):
    rates = [None]
    for i in range(1, len(errors)):
        rates.append(np.log(errors[i - 1] / errors[i]) / np.log(h[i - 1] / h[i]))
    return rates


def overall_rate(errors, h):
    return float(np.polyfit(np.log(h), np.log(errors), 1)[0])


def solve_direct(A, b):
    return spla.spsolve(A.tocsc(), b)


def solve_cg(A, b, name):
    A = A.tocsr()
    diag = A.diagonal()
    inv_diag = np.zeros_like(diag)
    mask = np.abs(diag) > 0.0
    inv_diag[mask] = 1.0 / diag[mask]
    M = spla.LinearOperator(A.shape, matvec=lambda x: inv_diag * x)

    try:
        u, info = spla.cg(A, b, M=M, rtol=1.0e-11, atol=0.0, maxiter=20000)
    except TypeError:
        u, info = spla.cg(A, b, M=M, tol=1.0e-11, maxiter=20000)

    if info != 0:
        print(f"  Warning: CG for {name} returned info={info}; using a direct sparse solve instead.")
        u = solve_direct(A, b)
    return u


def impose_dirichlet_rows(N, row_list, col_list, val_list, dirichlet, b):
    row_arr = np.asarray(row_list, dtype=int)
    col_arr = np.asarray(col_list, dtype=int)
    val_arr = np.asarray(val_list, dtype=float)

    keep = ~dirichlet[row_arr]
    row_arr = row_arr[keep]
    col_arr = col_arr[keep]
    val_arr = val_arr[keep]

    dir_idx = np.where(dirichlet)[0]
    row_arr = np.concatenate([row_arr, dir_idx])
    col_arr = np.concatenate([col_arr, dir_idx])
    val_arr = np.concatenate([val_arr, np.ones(len(dir_idx))])
    return sp.csc_matrix((val_arr, (row_arr, col_arr)), shape=(N, N))


def structured_q1_nodes(Nth, Nr):
    theta = np.linspace(0.0, 2.0 * np.pi, Nth, endpoint=False)
    r = np.linspace(R_IN, R_OUT, Nr)
    x_node = np.zeros(Nth * Nr)
    y_node = np.zeros(Nth * Nr)

    for i in range(Nth):
        for j in range(Nr):
            k = i * Nr + j
            x_node[k] = r[j] * np.cos(theta[i])
            y_node[k] = r[j] * np.sin(theta[i])

    tri_or_quad = np.zeros((Nth * (Nr - 1), 4), dtype=int)
    e = 0
    for i in range(Nth):
        i_next = 0 if i + 1 == Nth else i + 1
        for j in range(Nr - 1):
            tri_or_quad[e, 0] = i * Nr + j
            tri_or_quad[e, 1] = i_next * Nr + j
            tri_or_quad[e, 2] = i_next * Nr + (j + 1)
            tri_or_quad[e, 3] = i * Nr + (j + 1)
            e += 1

    return theta, r, x_node, y_node, tri_or_quad


def vertex_median_dual_fvm_q1(Nth, Nr):
    theta, r, x_node, y_node, quads = structured_q1_nodes(Nth, Nr)
    dtheta = 2.0 * np.pi / Nth
    dr = (R_OUT - R_IN) / (Nr - 1)
    N = Nth * Nr

    xi_seg = np.array([0.0, 0.5, 0.0, -0.5])
    eta_seg = np.array([-0.5, 0.0, 0.5, 0.0])

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for nodes in quads:
        xe = x_node[nodes]
        ye = y_node[nodes]
        cx = 0.25 * np.sum(xe)
        cy = 0.25 * np.sum(ye)

        mx = np.array([
            0.5 * (xe[0] + xe[1]),
            0.5 * (xe[1] + xe[2]),
            0.5 * (xe[2] + xe[3]),
            0.5 * (xe[3] + xe[0]),
        ])
        my = np.array([
            0.5 * (ye[0] + ye[1]),
            0.5 * (ye[1] + ye[2]),
            0.5 * (ye[2] + ye[3]),
            0.5 * (ye[3] + ye[0]),
        ])

        for s in range(4):
            xi = xi_seg[s]
            eta = eta_seg[s]
            dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])

            J11 = np.sum(dN_dxi * xe)
            J12 = np.sum(dN_dxi * ye)
            J21 = np.sum(dN_deta * xe)
            J22 = np.sum(dN_deta * ye)
            detJ = J11 * J22 - J12 * J21

            dN_dx = (J22 * dN_dxi - J12 * dN_deta) / detJ
            dN_dy = (-J21 * dN_dxi + J11 * dN_deta) / detJ

            dx_seg = cx - mx[s]
            dy_seg = cy - my[s]
            n_x = dy_seg
            n_y = -dx_seg

            v_left = s
            v_right = (s + 1) % 4
            for a in range(4):
                flux_coeff = dN_dx[a] * n_x + dN_dy[a] * n_y
                row_list.append(nodes[v_left])
                col_list.append(nodes[a])
                val_list.append(flux_coeff)
                row_list.append(nodes[v_right])
                col_list.append(nodes[a])
                val_list.append(-flux_coeff)

    dirichlet = np.zeros(N, dtype=bool)
    for i in range(Nth):
        inner = i * Nr
        outer = i * Nr + (Nr - 1)
        dirichlet[inner] = True
        dirichlet[outer] = True
        b[inner] = 0.0
        b[outer] = 1.5 * np.sin(theta[i])

    A = impose_dirichlet_rows(N, row_list, col_list, val_list, dirichlet, b)
    u = solve_direct(A, b).reshape(Nth, Nr)

    exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            exact[i, j] = u_exact_rt(r[j], theta[i])

    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(N),
        "dr": dr,
        "dtheta": dtheta,
        "r": r,
        "theta": theta,
    }


def cell_centered_fvm_q1(Nth, Nr):
    r_faces = np.linspace(R_IN, R_OUT, Nr)
    dr = (R_OUT - R_IN) / (Nr - 1)
    dtheta = 2.0 * np.pi / Nth
    theta_c = (np.arange(Nth) + 0.5) * dtheta
    Nr_cell = Nr - 1
    N = Nth * Nr_cell

    def idx(i, j):
        return i * Nr_cell + j

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for i in range(Nth):
        i_w = (i - 1) % Nth
        i_e = (i + 1) % Nth
        for j in range(Nr_cell):
            p = idx(i, j)
            diag = 0.0

            r_inner = r_faces[j]
            r_outer = r_faces[j + 1]
            a_theta = np.log(r_outer / r_inner) / dtheta

            for i_nb in (i_w, i_e):
                q = idx(i_nb, j)
                diag += a_theta
                row_list.append(p)
                col_list.append(q)
                val_list.append(-a_theta)

            if j == 0:
                coeff = r_inner * dtheta / (0.5 * dr)
                diag += coeff
                b[p] += coeff * 0.0
            else:
                coeff = r_inner * dtheta / dr
                diag += coeff
                row_list.append(p)
                col_list.append(idx(i, j - 1))
                val_list.append(-coeff)

            if j == Nr_cell - 1:
                coeff = r_outer * dtheta / (0.5 * dr)
                diag += coeff
                b[p] += coeff * (1.5 * np.sin(theta_c[i]))
            else:
                coeff = r_outer * dtheta / dr
                diag += coeff
                row_list.append(p)
                col_list.append(idx(i, j + 1))
                val_list.append(-coeff)

            row_list.append(p)
            col_list.append(p)
            val_list.append(diag)

    A = sp.csr_matrix((val_list, (row_list, col_list)), shape=(N, N))
    u_vec = solve_cg(A, b, "structured cell-centered Q1 FVM")
    u = u_vec.reshape(Nth, Nr_cell)

    r_c = 0.5 * (r_faces[:-1] + r_faces[1:])
    exact = np.zeros((Nth, Nr_cell))
    for i in range(Nth):
        for j in range(Nr_cell):
            exact[i, j] = u_exact_rt(r_c[j], theta_c[i])

    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(N),
        "dr": dr,
        "dtheta": dtheta,
        "r": r_c,
        "theta": theta_c,
    }


def finite_difference_structured(Nth, Nr):
    r = np.linspace(R_IN, R_OUT, Nr)
    theta = np.linspace(0.0, 2.0 * np.pi, Nth, endpoint=False)
    dr = r[1] - r[0]
    dtheta = theta[1] - theta[0]
    N = Nth * Nr

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for i in range(Nth):
        i_left = (i - 1) % Nth
        i_right = (i + 1) % Nth
        for j in range(Nr):
            k = i * Nr + j
            if j == 0:
                row_list.append(k)
                col_list.append(k)
                val_list.append(1.0)
                b[k] = 0.0
            elif j == Nr - 1:
                row_list.append(k)
                col_list.append(k)
                val_list.append(1.0)
                b[k] = 1.5 * np.sin(theta[i])
            else:
                rj = r[j]
                a_n = (rj + 0.5 * dr) / (rj * dr * dr)
                a_s = (rj - 0.5 * dr) / (rj * dr * dr)
                a_t = 1.0 / (rj * rj * dtheta * dtheta)
                a_c = -(a_n + a_s + 2.0 * a_t)
                row_list += [k, k, k, k, k]
                col_list += [
                    i * Nr + (j + 1),
                    i * Nr + (j - 1),
                    i_right * Nr + j,
                    i_left * Nr + j,
                    k,
                ]
                val_list += [a_n, a_s, a_t, a_t, a_c]

    A = sp.csc_matrix((val_list, (row_list, col_list)), shape=(N, N))
    u = solve_direct(A, b).reshape(Nth, Nr)
    exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            exact[i, j] = u_exact_rt(r[j], theta[i])
    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(N),
        "dr": dr,
        "dtheta": dtheta,
    }


def fem_q1_structured(Nth, Nr):
    theta, r, x_node, y_node, quads = structured_q1_nodes(Nth, Nr)
    dr = (R_OUT - R_IN) / (Nr - 1)
    dtheta = 2.0 * np.pi / Nth
    N = Nth * Nr
    gp = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    gw = np.array([1.0, 1.0])

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for nodes in quads:
        xe = x_node[nodes]
        ye = y_node[nodes]
        Ke = np.zeros((4, 4))

        for ig in range(2):
            for jg in range(2):
                xi = gp[ig]
                eta = gp[jg]
                wq = gw[ig] * gw[jg]
                dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
                dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])

                J11 = np.sum(dN_dxi * xe)
                J12 = np.sum(dN_dxi * ye)
                J21 = np.sum(dN_deta * xe)
                J22 = np.sum(dN_deta * ye)
                detJ = J11 * J22 - J12 * J21

                dN_dx = (J22 * dN_dxi - J12 * dN_deta) / detJ
                dN_dy = (-J21 * dN_dxi + J11 * dN_deta) / detJ
                Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * detJ * wq

        for a in range(4):
            for c in range(4):
                row_list.append(nodes[a])
                col_list.append(nodes[c])
                val_list.append(Ke[a, c])

    dirichlet = np.zeros(N, dtype=bool)
    for i in range(Nth):
        inner = i * Nr
        outer = i * Nr + (Nr - 1)
        dirichlet[inner] = True
        dirichlet[outer] = True
        b[inner] = 0.0
        b[outer] = 1.5 * np.sin(theta[i])

    A = impose_dirichlet_rows(N, row_list, col_list, val_list, dirichlet, b)
    u = solve_direct(A, b).reshape(Nth, Nr)
    exact = np.zeros((Nth, Nr))
    for i in range(Nth):
        for j in range(Nr):
            exact[i, j] = u_exact_rt(r[j], theta[i])
    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(N),
        "dr": dr,
        "dtheta": dtheta,
    }


def ensure_ccw_triangles(x_node, y_node, tri):
    tri = tri.copy()
    xe = x_node[tri]
    ye = y_node[tri]
    area2 = (xe[:, 1] - xe[:, 0]) * (ye[:, 2] - ye[:, 0]) - (xe[:, 2] - xe[:, 0]) * (ye[:, 1] - ye[:, 0])
    flip = area2 < 0.0
    tmp = tri[flip, 1].copy()
    tri[flip, 1] = tri[flip, 2]
    tri[flip, 2] = tmp
    return tri


def triangle_mean_edge_length(x_node, y_node, tri):
    edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    dx = x_node[edges[:, 0]] - x_node[edges[:, 1]]
    dy = y_node[edges[:, 0]] - y_node[edges[:, 1]]
    return float(np.mean(np.sqrt(dx * dx + dy * dy)))


def generate_unstructured_tri_mesh(h_target, mesh_id):
    gmsh.clear()
    gmsh.model.add(f"annulus_tri_{mesh_id}")
    outer = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, R_OUT, R_OUT)
    inner = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, R_IN, R_IN)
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
    tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags)}
    x_node = node_coords[:, 0].copy()
    y_node = node_coords[:, 1].copy()

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2)
    tri_list = []
    unsupported_2d = []
    for t, tags, nds in zip(elem_types, elem_tags, elem_node_tags):
        if t == 2:
            arr = np.asarray(nds, dtype=int).reshape(-1, 3)
            for row in arr:
                tri_list.append([tag_to_idx[int(row[0])], tag_to_idx[int(row[1])], tag_to_idx[int(row[2])]])
        elif len(tags) > 0:
            unsupported_2d.append((int(t), len(tags)))

    if unsupported_2d:
        raise RuntimeError(f"Gmsh generated unsupported 2D element types: {unsupported_2d}")
    if not tri_list:
        raise RuntimeError("Gmsh did not generate any P1 triangle elements.")

    tri = ensure_ccw_triangles(x_node, y_node, np.asarray(tri_list, dtype=int))
    return x_node, y_node, tri


def vertex_median_dual_fvm_p1(x_node, y_node, tri):
    N = len(x_node)
    Ne = len(tri)
    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for nodes in tri:
        xe = x_node[nodes]
        ye = y_node[nodes]
        area2 = (xe[1] - xe[0]) * (ye[2] - ye[0]) - (xe[2] - xe[0]) * (ye[1] - ye[0])

        dN_dx = np.array([ye[1] - ye[2], ye[2] - ye[0], ye[0] - ye[1]]) / area2
        dN_dy = np.array([xe[2] - xe[1], xe[0] - xe[2], xe[1] - xe[0]]) / area2

        cx = np.mean(xe)
        cy = np.mean(ye)
        mx = np.array([0.5 * (xe[0] + xe[1]), 0.5 * (xe[1] + xe[2]), 0.5 * (xe[2] + xe[0])])
        my = np.array([0.5 * (ye[0] + ye[1]), 0.5 * (ye[1] + ye[2]), 0.5 * (ye[2] + ye[0])])

        for s in range(3):
            dx_seg = cx - mx[s]
            dy_seg = cy - my[s]
            n_x = dy_seg
            n_y = -dx_seg

            v_left = s
            v_right = (s + 1) % 3
            for a in range(3):
                flux_coeff = dN_dx[a] * n_x + dN_dy[a] * n_y
                row_list.append(nodes[v_left])
                col_list.append(nodes[a])
                val_list.append(flux_coeff)
                row_list.append(nodes[v_right])
                col_list.append(nodes[a])
                val_list.append(-flux_coeff)

    r_node = np.sqrt(x_node * x_node + y_node * y_node)
    theta_node = np.arctan2(y_node, x_node)
    dirichlet = (np.abs(r_node - R_IN) < 1.0e-6) | (np.abs(r_node - R_OUT) < 1.0e-6)
    on_outer = np.abs(r_node - R_OUT) < 1.0e-6
    b[on_outer] = 1.5 * np.sin(theta_node[on_outer])

    A = impose_dirichlet_rows(N, row_list, col_list, val_list, dirichlet, b)
    u = solve_direct(A, b)
    exact = u_exact_xy(x_node, y_node)
    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(N),
        "h": triangle_mean_edge_length(x_node, y_node, tri),
        "nodes": N,
        "elements": Ne,
    }


def cell_centered_fvm_p1(x_node, y_node, tri):
    Ne = len(tri)
    cent_x = np.mean(x_node[tri], axis=1)
    cent_y = np.mean(y_node[tri], axis=1)

    face_to_cells = defaultdict(list)
    for e, nodes in enumerate(tri):
        for a, c in ((0, 1), (1, 2), (2, 0)):
            n0 = int(nodes[a])
            n1 = int(nodes[c])
            key = (min(n0, n1), max(n0, n1))
            face_to_cells[key].append(e)

    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(Ne)
    diag = np.zeros(Ne)

    for (n0, n1), cells in face_to_cells.items():
        x0 = x_node[n0]
        y0 = y_node[n0]
        x1 = x_node[n1]
        y1 = y_node[n1]
        dx = x1 - x0
        dy = y1 - y0
        face_len = np.sqrt(dx * dx + dy * dy)
        if face_len == 0.0:
            continue

        if len(cells) == 2:
            p, q = cells
            dcx = cent_x[q] - cent_x[p]
            dcy = cent_y[q] - cent_y[p]
            dist = np.sqrt(dcx * dcx + dcy * dcy)
            coeff = face_len / dist
            diag[p] += coeff
            diag[q] += coeff
            row_list += [p, q]
            col_list += [q, p]
            val_list += [-coeff, -coeff]
        elif len(cells) == 1:
            p = cells[0]
            r0 = np.sqrt(x0 * x0 + y0 * y0)
            r1 = np.sqrt(x1 * x1 + y1 * y1)
            face_mid_x = 0.5 * (x0 + x1)
            face_mid_y = 0.5 * (y0 + y1)
            theta_face = np.arctan2(face_mid_y, face_mid_x)

            if abs(r0 - R_IN) < 1.0e-6 and abs(r1 - R_IN) < 1.0e-6:
                u_boundary = 0.0
            elif abs(r0 - R_OUT) < 1.0e-6 and abs(r1 - R_OUT) < 1.0e-6:
                u_boundary = 1.5 * np.sin(theta_face)
            else:
                raise RuntimeError("A triangular boundary face was not detected as inner or outer annulus boundary.")

            dist = abs(dx * (cent_y[p] - y0) - dy * (cent_x[p] - x0)) / face_len
            coeff = face_len / max(dist, 1.0e-14)
            diag[p] += coeff
            b[p] += coeff * u_boundary
        else:
            raise RuntimeError("A mesh face has more than two adjacent cells.")

    for e in range(Ne):
        row_list.append(e)
        col_list.append(e)
        val_list.append(diag[e])

    A = sp.csr_matrix((val_list, (row_list, col_list)), shape=(Ne, Ne))
    u = solve_cg(A, b, "unstructured cell-centered P1 FVM")
    exact = u_exact_xy(cent_x, cent_y)
    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(Ne),
        "h": triangle_mean_edge_length(x_node, y_node, tri),
        "nodes": Ne,
        "elements": Ne,
        "cent_x": cent_x,
        "cent_y": cent_y,
    }


def fem_p1_unstructured(x_node, y_node, tri):
    N = len(x_node)
    row_list = []
    col_list = []
    val_list = []
    b = np.zeros(N)

    for nodes in tri:
        xe = x_node[nodes]
        ye = y_node[nodes]
        area2 = (xe[1] - xe[0]) * (ye[2] - ye[0]) - (xe[2] - xe[0]) * (ye[1] - ye[0])
        area = 0.5 * abs(area2)

        dN_dx = np.array([ye[1] - ye[2], ye[2] - ye[0], ye[0] - ye[1]]) / area2
        dN_dy = np.array([xe[2] - xe[1], xe[0] - xe[2], xe[1] - xe[0]]) / area2
        Ke = area * (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy))

        for a in range(3):
            for c in range(3):
                row_list.append(nodes[a])
                col_list.append(nodes[c])
                val_list.append(Ke[a, c])

    r_node = np.sqrt(x_node * x_node + y_node * y_node)
    theta_node = np.arctan2(y_node, x_node)
    dirichlet = (np.abs(r_node - R_IN) < 1.0e-6) | (np.abs(r_node - R_OUT) < 1.0e-6)
    on_outer = np.abs(r_node - R_OUT) < 1.0e-6
    b[on_outer] = 1.5 * np.sin(theta_node[on_outer])

    A = impose_dirichlet_rows(N, row_list, col_list, val_list, dirichlet, b)
    u = solve_direct(A, b)
    exact = u_exact_xy(x_node, y_node)
    diff = u - exact
    return {
        "u": u,
        "exact": exact,
        "diff": diff,
        "error": np.linalg.norm(diff) / np.sqrt(N),
        "h": triangle_mean_edge_length(x_node, y_node, tri),
        "nodes": N,
    }


def print_structured_fvm_table(meshes, vertex_errors, cell_errors, dr, dtheta):
    rv = pair_rates(vertex_errors, dr)
    rc = pair_rates(cell_errors, dr)
    print("\n=== Structured quadrilateral FVM: vertex-centered median-dual vs cell-centered ===")
    print(f"{'Mesh':<14} {'dr':<11} {'dtheta':<11} {'Vertex err':<13} {'V rate':<8} {'Cell err':<13} {'C rate':<8}")
    for i, mesh in enumerate(meshes):
        rv_text = "---" if rv[i] is None else f"{rv[i]:.2f}"
        rc_text = "---" if rc[i] is None else f"{rc[i]:.2f}"
        print(
            f"{mesh[0]}x{mesh[1]:<9} {dr[i]:<11.6f} {dtheta[i]:<11.6f} "
            f"{vertex_errors[i]:<13.4e} {rv_text:<8} {cell_errors[i]:<13.4e} {rc_text:<8}"
        )
    print(f"  Vertex-centered median-dual slope: {overall_rate(vertex_errors, dr):.2f}")
    print(f"  Cell-centered slope              : {overall_rate(cell_errors, dr):.2f}")


def print_unstructured_fvm_table(h, nodes, tris, vertex_errors, cell_errors):
    rv = pair_rates(vertex_errors, h)
    rc = pair_rates(cell_errors, h)
    print("\n=== Unstructured triangular FVM: vertex-centered median-dual vs cell-centered ===")
    print(f"{'Nodes':<9} {'Triangles':<11} {'h_mean':<11} {'Vertex err':<13} {'V rate':<8} {'Cell err':<13} {'C rate':<8}")
    for i in range(len(h)):
        rv_text = "---" if rv[i] is None else f"{rv[i]:.2f}"
        rc_text = "---" if rc[i] is None else f"{rc[i]:.2f}"
        print(
            f"{nodes[i]:<9} {tris[i]:<11} {h[i]:<11.6f} "
            f"{vertex_errors[i]:<13.4e} {rv_text:<8} {cell_errors[i]:<13.4e} {rc_text:<8}"
        )
    print(f"  Vertex-centered median-dual slope: {overall_rate(vertex_errors, h):.2f}")
    print(f"  Cell-centered slope              : {overall_rate(cell_errors, h):.2f}")


def print_baseline_table(meshes, fd_errors, fem_q1_errors, p1_nodes, h_tri, fem_p1_errors, dr):
    print("\n=== Baseline comparison methods required by the project ===")
    print("Structured finite difference and structured Q1 FEM:")
    print(f"{'Mesh':<14} {'FD error':<13} {'FD rate':<8} {'FEM Q1 error':<13} {'FEM rate':<8}")
    r_fd = pair_rates(fd_errors, dr)
    r_fe = pair_rates(fem_q1_errors, dr)
    for i, mesh in enumerate(meshes):
        rfd_text = "---" if r_fd[i] is None else f"{r_fd[i]:.2f}"
        rfe_text = "---" if r_fe[i] is None else f"{r_fe[i]:.2f}"
        print(f"{mesh[0]}x{mesh[1]:<9} {fd_errors[i]:<13.4e} {rfd_text:<8} {fem_q1_errors[i]:<13.4e} {rfe_text:<8}")
    print(f"  FD slope    : {overall_rate(fd_errors, dr):.2f}")
    print(f"  FEM Q1 slope: {overall_rate(fem_q1_errors, dr):.2f}")

    print("\nUnstructured P1 FEM on the same Gmsh meshes:")
    print(f"{'Nodes':<9} {'h_mean':<11} {'FEM P1 error':<13} {'FEM rate':<8}")
    r_p1 = pair_rates(fem_p1_errors, h_tri)
    for i in range(len(h_tri)):
        rp1_text = "---" if r_p1[i] is None else f"{r_p1[i]:.2f}"
        print(f"{p1_nodes[i]:<9} {h_tri[i]:<11.6f} {fem_p1_errors[i]:<13.4e} {rp1_text:<8}")
    print(f"  FEM P1 slope: {overall_rate(fem_p1_errors, h_tri):.2f}")


def save_convergence_plot(path, title, xlabel, series, reference_order=2.0):
    fig, ax = plt.subplots(figsize=(8, 6))
    for h, err, label, marker in series:
        ax.loglog(h, err, marker, linewidth=1.8, markersize=7, label=label)

    h_ref = np.asarray(series[0][0])
    e_ref = np.asarray(series[0][1])
    c_ref = e_ref[0] / (h_ref[0] ** reference_order)
    ax.loglog(h_ref, c_ref * h_ref ** reference_order, "k--", alpha=0.45, label=f"O(h^{reference_order:g})")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalized L2 error")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_structured_contour(path, title, result, cell_centered=False, error=False):
    theta = result["theta"]
    r = result["r"]
    values = np.abs(result["diff"]) if error else result["u"]
    Nth = len(theta)
    Nr = len(r)

    X = np.zeros((Nth + 1, Nr))
    Y = np.zeros((Nth + 1, Nr))
    Z = np.zeros((Nth + 1, Nr))
    for i in range(Nth):
        for j in range(Nr):
            X[i, j] = r[j] * np.cos(theta[i])
            Y[i, j] = r[j] * np.sin(theta[i])
            Z[i, j] = values[i, j]
    X[Nth, :] = X[0, :]
    Y[Nth, :] = Y[0, :]
    Z[Nth, :] = Z[0, :]

    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.contourf(X, Y, Z, levels=40, cmap="magma" if error else "viridis")
    fig.colorbar(cf, ax=ax, label="|error|" if error else "u")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    suffix = "cell centered" if cell_centered else "vertex median-dual"
    ax.set_title(f"{title} ({suffix})")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_tri_vertex_contour(path, title, x_node, y_node, tri, result, error=False):
    triang = mtri.Triangulation(x_node, y_node, tri)
    values = np.abs(result["diff"]) if error else result["u"]
    fig, ax = plt.subplots(figsize=(7, 6))
    cf = ax.tricontourf(triang, values, levels=40, cmap="magma" if error else "viridis")
    fig.colorbar(cf, ax=ax, label="|error|" if error else "u")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{title} (vertex median-dual)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_tri_cell_contour(path, title, x_node, y_node, tri, result, error=False):
    triang = mtri.Triangulation(x_node, y_node, tri)
    values = np.abs(result["diff"]) if error else result["u"]
    fig, ax = plt.subplots(figsize=(7, 6))
    pc = ax.tripcolor(triang, facecolors=values, shading="flat", cmap="magma" if error else "viridis")
    fig.colorbar(pc, ax=ax, label="|error|" if error else "u")
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{title} (cell centered)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Project 3 full comparison solver")
    print("Vertex-centered FVM type: MEDIAN DUAL (edge midpoints connected to element centroids).")
    print("Cell-centered FVM type  : cell-face flux balance with unknowns at cell centers.")

    q1_vertex = []
    q1_cell = []
    fd = []
    fem_q1 = []

    for mesh in STRUCTURED_MESHES:
        Nth, Nr = mesh
        print(f"\nSolving structured mesh {Nth}x{Nr} ...")
        q1_vertex.append(vertex_median_dual_fvm_q1(Nth, Nr))
        q1_cell.append(cell_centered_fvm_q1(Nth, Nr))
        fd.append(finite_difference_structured(Nth, Nr))
        fem_q1.append(fem_q1_structured(Nth, Nr))

    tri_meshes = []
    p1_vertex = []
    p1_cell = []
    fem_p1 = []

    print("\nGenerating unstructured Gmsh triangle meshes ...")
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        for i, h_target in enumerate(TRI_TARGET_H):
            print(f"  Solving triangular mesh target h={h_target} ...")
            x_node, y_node, tri = generate_unstructured_tri_mesh(h_target, i)
            tri_meshes.append((x_node, y_node, tri))
            p1_vertex.append(vertex_median_dual_fvm_p1(x_node, y_node, tri))
            p1_cell.append(cell_centered_fvm_p1(x_node, y_node, tri))
            fem_p1.append(fem_p1_unstructured(x_node, y_node, tri))
    finally:
        gmsh.finalize()

    dr = np.array([item["dr"] for item in q1_vertex])
    dtheta = np.array([item["dtheta"] for item in q1_vertex])
    q1_vertex_errors = np.array([item["error"] for item in q1_vertex])
    q1_cell_errors = np.array([item["error"] for item in q1_cell])
    fd_errors = np.array([item["error"] for item in fd])
    fem_q1_errors = np.array([item["error"] for item in fem_q1])

    h_tri = np.array([item["h"] for item in p1_vertex])
    p1_nodes = np.array([item["nodes"] for item in p1_vertex])
    p1_tris = np.array([item["elements"] for item in p1_vertex])
    p1_vertex_errors = np.array([item["error"] for item in p1_vertex])
    p1_cell_errors = np.array([item["error"] for item in p1_cell])
    fem_p1_errors = np.array([item["error"] for item in fem_p1])

    print_structured_fvm_table(STRUCTURED_MESHES, q1_vertex_errors, q1_cell_errors, dr, dtheta)
    print_unstructured_fvm_table(h_tri, p1_nodes, p1_tris, p1_vertex_errors, p1_cell_errors)
    print_baseline_table(STRUCTURED_MESHES, fd_errors, fem_q1_errors, p1_nodes, h_tri, fem_p1_errors, dr)

    print("\n=== Combined error comparison ===")
    print(f"{'Level':<8} {'Q1 vertex':<13} {'Q1 cell':<13} {'P1 vertex':<13} {'P1 cell':<13} {'FD':<13} {'FEM Q1':<13} {'FEM P1':<13}")
    for i in range(len(STRUCTURED_MESHES)):
        print(
            f"{i + 1:<8} {q1_vertex_errors[i]:<13.4e} {q1_cell_errors[i]:<13.4e} "
            f"{p1_vertex_errors[i]:<13.4e} {p1_cell_errors[i]:<13.4e} "
            f"{fd_errors[i]:<13.4e} {fem_q1_errors[i]:<13.4e} {fem_p1_errors[i]:<13.4e}"
        )
    print(
        f"{'Slope':<8} {overall_rate(q1_vertex_errors, dr):<13.2f} {overall_rate(q1_cell_errors, dr):<13.2f} "
        f"{overall_rate(p1_vertex_errors, h_tri):<13.2f} {overall_rate(p1_cell_errors, h_tri):<13.2f} "
        f"{overall_rate(fd_errors, dr):<13.2f} {overall_rate(fem_q1_errors, dr):<13.2f} {overall_rate(fem_p1_errors, h_tri):<13.2f}"
    )

    save_convergence_plot(
        os.path.join(OUT_DIR, "q1_structured_vertex_median_vs_cell.png"),
        "Structured quadrilateral FVM: vertex median-dual vs cell-centered",
        "h = dr",
        [
            (dr, q1_vertex_errors, f"Q1 vertex median-dual, slope={overall_rate(q1_vertex_errors, dr):.2f}", "bo-"),
            (dr, q1_cell_errors, f"Q1 cell-centered, slope={overall_rate(q1_cell_errors, dr):.2f}", "rs-"),
            (dr, fd_errors, f"FDM, slope={overall_rate(fd_errors, dr):.2f}", "k^-"),
            (dr, fem_q1_errors, f"FEM Q1, slope={overall_rate(fem_q1_errors, dr):.2f}", "gd-"),
        ],
    )

    save_convergence_plot(
        os.path.join(OUT_DIR, "p1_unstructured_vertex_median_vs_cell.png"),
        "Unstructured triangular FVM: vertex median-dual vs cell-centered",
        "h = mean triangle edge length",
        [
            (h_tri, p1_vertex_errors, f"P1 vertex median-dual, slope={overall_rate(p1_vertex_errors, h_tri):.2f}", "mo-"),
            (h_tri, p1_cell_errors, f"P1 cell-centered, slope={overall_rate(p1_cell_errors, h_tri):.2f}", "rs-"),
            (h_tri, fem_p1_errors, f"FEM P1, slope={overall_rate(fem_p1_errors, h_tri):.2f}", "c^-"),
        ],
    )

    save_convergence_plot(
        os.path.join(OUT_DIR, "all_methods_combined.png"),
        "Project 3 all-method convergence comparison",
        "h = dr for structured methods, h_mean for unstructured methods",
        [
            (dr, q1_vertex_errors, f"Q1 vertex median-dual, slope={overall_rate(q1_vertex_errors, dr):.2f}", "bo-"),
            (dr, q1_cell_errors, f"Q1 cell-centered, slope={overall_rate(q1_cell_errors, dr):.2f}", "rs-"),
            (h_tri, p1_vertex_errors, f"P1 vertex median-dual, slope={overall_rate(p1_vertex_errors, h_tri):.2f}", "mD-"),
            (h_tri, p1_cell_errors, f"P1 cell-centered, slope={overall_rate(p1_cell_errors, h_tri):.2f}", "yP-"),
            (dr, fd_errors, f"FDM, slope={overall_rate(fd_errors, dr):.2f}", "k^-"),
            (dr, fem_q1_errors, f"FEM Q1, slope={overall_rate(fem_q1_errors, dr):.2f}", "gd-"),
            (h_tri, fem_p1_errors, f"FEM P1, slope={overall_rate(fem_p1_errors, h_tri):.2f}", "c*-"),
        ],
    )

    save_structured_contour(
        os.path.join(OUT_DIR, "q1_vertex_median_solution.png"),
        "Q1 FVM solution",
        q1_vertex[-1],
        cell_centered=False,
        error=False,
    )
    save_structured_contour(
        os.path.join(OUT_DIR, "q1_vertex_median_error.png"),
        "Q1 FVM absolute error",
        q1_vertex[-1],
        cell_centered=False,
        error=True,
    )
    save_structured_contour(
        os.path.join(OUT_DIR, "q1_cell_centered_solution.png"),
        "Q1 FVM solution",
        q1_cell[-1],
        cell_centered=True,
        error=False,
    )
    save_structured_contour(
        os.path.join(OUT_DIR, "q1_cell_centered_error.png"),
        "Q1 FVM absolute error",
        q1_cell[-1],
        cell_centered=True,
        error=True,
    )

    x_node, y_node, tri = tri_meshes[-1]
    save_tri_vertex_contour(
        os.path.join(OUT_DIR, "p1_vertex_median_solution.png"),
        "P1 FVM solution",
        x_node,
        y_node,
        tri,
        p1_vertex[-1],
        error=False,
    )
    save_tri_vertex_contour(
        os.path.join(OUT_DIR, "p1_vertex_median_error.png"),
        "P1 FVM absolute error",
        x_node,
        y_node,
        tri,
        p1_vertex[-1],
        error=True,
    )
    save_tri_cell_contour(
        os.path.join(OUT_DIR, "p1_cell_centered_solution.png"),
        "P1 FVM solution",
        x_node,
        y_node,
        tri,
        p1_cell[-1],
        error=False,
    )
    save_tri_cell_contour(
        os.path.join(OUT_DIR, "p1_cell_centered_error.png"),
        "P1 FVM absolute error",
        x_node,
        y_node,
        tri,
        p1_cell[-1],
        error=True,
    )

    print(f"\nSaved figures to: {OUT_DIR}")


if __name__ == "__main__":
    main()
