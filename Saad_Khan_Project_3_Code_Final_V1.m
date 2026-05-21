% Project 3 - Laplace equation on the annulus using FVM (vertex-centered median-dual)
% Author: Saad Khan (503251133)
%
% Part 1: Vertex-centered median-dual FVM with Q1 quadrilateral elements (structured)
% Part 2: Vertex-centered median-dual FVM with P1 triangular elements (unstructured, Gmsh)
% Plus: FDM (5-point polar), Q1 FEM (structured, 2x2 Gauss), P1 FEM (unstructured, 3-point Gauss)
%
% NOTE: This script requires the gmsh MATLAB SDK to be installed and on the MATLAB path.
%       Download from https://gmsh.info/ and add the lib/ folder to your MATLAB path:
%           addpath('C:\path\to\gmsh-sdk\lib');

clear; clc; close all;
if ~exist('Figures_MATLAB_Project3', 'dir')                                 % Create output folder for all figures
    mkdir('Figures_MATLAB_Project3');
end

% ============================================================
% Part 1: Vertex-centered median-dual FVM with Q1 quadrilateral elements
% ============================================================

Mesh1 = [81, 41; 161, 81; 321, 161];                                        % (Nth, Nr) node grids for FVM Q1

n_mesh1      = size(Mesh1, 1);
errors1      = zeros(n_mesh1, 1);                                           % L2 error for each mesh
delta_r1     = zeros(n_mesh1, 1);                                           % Radial spacing for each mesh
delta_theta1 = zeros(n_mesh1, 1);                                           % Angular spacing for each mesh

% Reference-coordinate midpoints of the 4 internal sub-CV segments (m_s -> centroid c)
% In (xi, eta): centroid = (0,0); m_1=(0,-1); m_2=(1,0); m_3=(0,1); m_4=(-1,0)
xi_seg  = [0.0,  0.5,  0.0, -0.5];                                          % xi at midpoint of segment s = 1,2,3,4
eta_seg = [-0.5, 0.0,  0.5,  0.0];                                          % eta at midpoint of segment s = 1,2,3,4

u_fvm_q1_finest  = [];                                                      % Cached finest Q1 FVM solution for contour plot
err_fvm_q1_finest = [];
r_fvm_q1_finest  = [];
th_fvm_q1_finest = [];

for m = 1:n_mesh1

    Nth = Mesh1(m, 1);
    Nr  = Mesh1(m, 2);

    th  = linspace(0.0, 2.0*pi, Nth+1);                                     % Angular grid + extra endpoint
    th  = th(1:end-1);                                                      % Remove repeated endpoint (periodic)
    r   = linspace(1.0, 2.0, Nr);                                           % Radial grid from r=1 to r=2
    dth = 2.0*pi / Nth;                                                     % Angular spacing
    dr  = (2.0 - 1.0) / (Nr - 1);                                           % Radial spacing
    N   = Nth * Nr;                                                         % Total number of nodes (unknowns)

    x_node = zeros(N, 1);                                                   % Physical x-coordinate of each node
    y_node = zeros(N, 1);                                                   % Physical y-coordinate of each node
    for i = 1:Nth                                                           % Loop over theta direction
        for j = 1:Nr                                                        % Loop over radial direction
            k = (i-1)*Nr + j;                                               % Map (i, j) to global node index k (1-based)
            x_node(k) = r(j) * cos(th(i));                                  % x = r*cos(theta)
            y_node(k) = r(j) * sin(th(i));                                  % y = r*sin(theta)
        end
    end

    Ne  = Nth * (Nr - 1);                                                   % Number of Q1 elements (periodic wrap in theta)
    nec = zeros(Ne, 4);                                                     % Element connectivity table (4 nodes per element)
    e = 0;                                                                  % Element counter
    for i = 1:Nth                                                           % Loop over theta direction of elements
        if i == Nth                                                         % Periodic wrap: if i is the last theta index
            i_next = 1;                                                     % then the next column wraps to i=1
        else
            i_next = i + 1;
        end
        for j = 1:(Nr - 1)                                                  % Loop over radial direction of elements
            e = e + 1;
            nec(e, 1) = (i-1)*Nr + j;                                       % Local node 1 (xi=-1, eta=-1)
            nec(e, 2) = (i_next-1)*Nr + j;                                  % Local node 2 (xi=+1, eta=-1)
            nec(e, 3) = (i_next-1)*Nr + (j+1);                              % Local node 3 (xi=+1, eta=+1)
            nec(e, 4) = (i-1)*Nr + (j+1);                                   % Local node 4 (xi=-1, eta=+1)
        end
    end

    nnz_est  = Ne * 4 * 4 * 2;                                              % Upper bound on number of sparse entries
    row_list = zeros(nnz_est, 1);                                           % Row indices for sparse matrix entries
    col_list = zeros(nnz_est, 1);                                           % Column indices for sparse matrix entries
    val_list = zeros(nnz_est, 1);                                           % Values of sparse matrix entries
    idx_ptr  = 0;                                                           % Running pointer into row/col/val lists
    b = zeros(N, 1);                                                        % Right-hand side vector b in A*u = b

    for e = 1:Ne                                                            % Loop over all Q1 elements
        nodes = nec(e, :);                                                  % Global node indices of this element
        xe = x_node(nodes);                                                 % x-coords of the 4 element vertices
        ye = y_node(nodes);                                                 % y-coords of the 4 element vertices

        cx = 0.25*(xe(1) + xe(2) + xe(3) + xe(4));                          % Element centroid x in physical space
        cy = 0.25*(ye(1) + ye(2) + ye(3) + ye(4));                          % Element centroid y in physical space

        mx = zeros(4, 1);                                                   % Edge midpoint x-coordinates
        my = zeros(4, 1);                                                   % Edge midpoint y-coordinates
        mx(1) = 0.5*(xe(1) + xe(2)); my(1) = 0.5*(ye(1) + ye(2));           % m_1 midpoint of edge v_1 -> v_2
        mx(2) = 0.5*(xe(2) + xe(3)); my(2) = 0.5*(ye(2) + ye(3));           % m_2 midpoint of edge v_2 -> v_3
        mx(3) = 0.5*(xe(3) + xe(4)); my(3) = 0.5*(ye(3) + ye(4));           % m_3 midpoint of edge v_3 -> v_4
        mx(4) = 0.5*(xe(4) + xe(1)); my(4) = 0.5*(ye(4) + ye(1));           % m_4 midpoint of edge v_4 -> v_1

        for s = 1:4                                                         % Loop over 4 internal sub-CV segments (m_s -> c)
            xi  = xi_seg(s);                                                % Reference xi at segment midpoint
            eta = eta_seg(s);                                               % Reference eta at segment midpoint

            dN_dxi  = 0.25 * [-(1-eta),  (1-eta), (1+eta), -(1+eta)];       % dN_a/dxi at (xi, eta)
            dN_deta = 0.25 * [-(1-xi),  -(1+xi),  (1+xi),  (1-xi)];         % dN_a/deta at (xi, eta)

            J11 = sum(dN_dxi  .* xe.');                                     % Jacobian entry dx/dxi
            J12 = sum(dN_dxi  .* ye.');                                     % Jacobian entry dy/dxi
            J21 = sum(dN_deta .* xe.');                                     % Jacobian entry dx/deta
            J22 = sum(dN_deta .* ye.');                                     % Jacobian entry dy/deta
            detJ = J11*J22 - J12*J21;                                       % Determinant of the Jacobian

            dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ;                     % Shape function derivatives w.r.t. x
            dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ;                     % Shape function derivatives w.r.t. y

            dx_seg = cx - mx(s);                                            % Segment tangent x: from m_s toward c
            dy_seg = cy - my(s);                                            % Segment tangent y: from m_s toward c
            n_x = dy_seg;                                                   % 90 deg clockwise rotation -> outward normal area x
            n_y = -dx_seg;                                                  % 90 deg clockwise rotation -> outward normal area y

            v_left  = s;                                                    % SCV to the left of the m_s->c traversal
            v_right = mod(s, 4) + 1;                                        % SCV to the right of the m_s->c traversal

            for a = 1:4                                                     % Loop over 4 shape functions
                flux_coeff = dN_dx(a)*n_x + dN_dy(a)*n_y;                   % Coefficient (grad N_a) . n_area
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = nodes(v_left);   col_list(idx_ptr) = nodes(a); val_list(idx_ptr) =  flux_coeff;
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = nodes(v_right);  col_list(idx_ptr) = nodes(a); val_list(idx_ptr) = -flux_coeff;
            end
        end
    end
    row_list = row_list(1:idx_ptr);                                         % Trim unused entries
    col_list = col_list(1:idx_ptr);
    val_list = val_list(1:idx_ptr);

    dirichlet = false(N, 1);                                                % Boolean mask of Dirichlet nodes
    for i = 1:Nth                                                           % Loop over theta direction
        k = (i-1)*Nr + 1;                                                   % Inner boundary node at r = 1
        dirichlet(k) = true;
        b(k) = 0.0;                                                         % u = 0 at the inner wall
        k = (i-1)*Nr + Nr;                                                  % Outer boundary node at r = 2
        dirichlet(k) = true;
        b(k) = 1.5 * sin(th(i));                                            % u = 1.5*sin(theta) at the outer wall
    end

    keep = ~dirichlet(row_list);                                            % Keep only entries whose row is NOT Dirichlet
    row_list = row_list(keep);
    col_list = col_list(keep);
    val_list = val_list(keep);
    dir_idx  = find(dirichlet);                                             % Indices of all Dirichlet nodes
    row_list = [row_list; dir_idx];                                         % Add diagonal rows for Dirichlet
    col_list = [col_list; dir_idx];                                         % Add diagonal cols for Dirichlet
    val_list = [val_list; ones(length(dir_idx), 1)];                        % Identity row diagonal = 1

    A  = sparse(row_list, col_list, val_list, N, N);                        % Build the sparse matrix A
    u  = A \ b;                                                             % Solve A*u = b
    u_2d = reshape(u, Nr, Nth).';                                           % Reshape 1D solution to (theta, r) grid

    u_exact = zeros(Nth, Nr);                                               % Array for the analytical solution
    for i = 1:Nth
        for j = 1:Nr
            u_exact(i, j) = (r(j) - 1.0/r(j)) * sin(th(i));                 % Exact: u = (r - 1/r)*sin(theta)
        end
    end

    diff_uv = u_2d - u_exact;                                               % Pointwise difference
    error   = norm(diff_uv(:)) / sqrt(N);                                   % L2 error normalised by sqrt(N)

    errors1(m)      = error;
    delta_r1(m)     = dr;
    delta_theta1(m) = dth;

    if m == n_mesh1
        u_fvm_q1_finest   = u_2d;                                           % Cache for contour plot
        err_fvm_q1_finest = diff_uv;
        r_fvm_q1_finest   = r;
        th_fvm_q1_finest  = th;
    end
end

p_r1  = polyfit(log(delta_r1),     log(errors1), 1);                        % Overall convergence order w.r.t. dr
slope_r1  = p_r1(1);
p_th1 = polyfit(log(delta_theta1), log(errors1), 1);                        % Overall convergence order w.r.t. dtheta
slope_th1 = p_th1(1);

% ============================================================
% Finite Difference Method (5-point central, polar coords) for comparison
% ============================================================

MeshFD = [81, 41; 161, 81; 321, 161];

n_meshFD      = size(MeshFD, 1);
errorsFD      = zeros(n_meshFD, 1);
delta_rFD     = zeros(n_meshFD, 1);
delta_thetaFD = zeros(n_meshFD, 1);

for m = 1:n_meshFD

    Nth = MeshFD(m, 1);
    Nr  = MeshFD(m, 2);

    r   = linspace(1.0, 2.0, Nr);
    th  = linspace(0.0, 2.0*pi, Nth+1);
    th  = th(1:end-1);
    d_r  = r(2) - r(1);
    d_th = th(2) - th(1);
    N    = Nth * Nr;

    nnz_est  = Nth * Nr * 6;
    row_list = zeros(nnz_est, 1);
    col_list = zeros(nnz_est, 1);
    val_list = zeros(nnz_est, 1);
    idx_ptr  = 0;
    b = zeros(N, 1);

    for i = 1:Nth
        for j = 1:Nr
            k = (i-1)*Nr + j;

            if j == 1                                                       % Inner boundary at r = 1
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = k; col_list(idx_ptr) = k; val_list(idx_ptr) = 1.0;
                b(k) = 0.0;

            elseif j == Nr                                                  % Outer boundary at r = 2
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = k; col_list(idx_ptr) = k; val_list(idx_ptr) = 1.0;
                b(k) = 1.5 * sin(th(i));

            else                                                            % Interior: 5-point Laplacian in polar coords
                rj  = r(j);
                aN  = (rj + d_r/2) / (rj * d_r^2);
                aS  = (rj - d_r/2) / (rj * d_r^2);
                aEW = 1.0 / (rj^2 * d_th^2);
                aC  = -(aN + aS + 2*aEW);

                if i == Nth
                    i_right = 1;
                else
                    i_right = i + 1;
                end
                if i == 1
                    i_left = Nth;
                else
                    i_left = i - 1;
                end

                idx_ptr = idx_ptr + 1; row_list(idx_ptr) = k; col_list(idx_ptr) = (i-1)*Nr + j+1;       val_list(idx_ptr) = aN;
                idx_ptr = idx_ptr + 1; row_list(idx_ptr) = k; col_list(idx_ptr) = (i-1)*Nr + j-1;       val_list(idx_ptr) = aS;
                idx_ptr = idx_ptr + 1; row_list(idx_ptr) = k; col_list(idx_ptr) = (i_right-1)*Nr + j;   val_list(idx_ptr) = aEW;
                idx_ptr = idx_ptr + 1; row_list(idx_ptr) = k; col_list(idx_ptr) = (i_left -1)*Nr + j;   val_list(idx_ptr) = aEW;
                idx_ptr = idx_ptr + 1; row_list(idx_ptr) = k; col_list(idx_ptr) = k;                    val_list(idx_ptr) = aC;
            end
        end
    end
    row_list = row_list(1:idx_ptr);
    col_list = col_list(1:idx_ptr);
    val_list = val_list(1:idx_ptr);

    A  = sparse(row_list, col_list, val_list, N, N);
    u  = A \ b;
    u_2d = reshape(u, Nr, Nth).';

    u_exact = zeros(Nth, Nr);
    for i = 1:Nth
        for j = 1:Nr
            u_exact(i, j) = (r(j) - 1.0/r(j)) * sin(th(i));
        end
    end

    diff_uv = u_2d - u_exact;
    error   = norm(diff_uv(:)) / sqrt(N);

    errorsFD(m)      = error;
    delta_rFD(m)     = d_r;
    delta_thetaFD(m) = d_th;
end

p_rFD  = polyfit(log(delta_rFD),     log(errorsFD), 1);  slope_rFD  = p_rFD(1);
p_thFD = polyfit(log(delta_thetaFD), log(errorsFD), 1);  slope_thFD = p_thFD(1);

% ============================================================
% Finite Element Method (Q1, structured) for comparison
% ============================================================

MeshFE = [81, 41; 161, 81; 321, 161];

n_meshFE      = size(MeshFE, 1);
errorsFE      = zeros(n_meshFE, 1);
delta_rFE     = zeros(n_meshFE, 1);
delta_thetaFE = zeros(n_meshFE, 1);

gp_fe = [-1.0/sqrt(3.0), 1.0/sqrt(3.0)];                                    % 2-point Gauss-Legendre points on [-1, 1]
gw_fe = [1.0, 1.0];                                                         % 2-point Gauss-Legendre weights

for m = 1:n_meshFE

    Nth = MeshFE(m, 1);
    Nr  = MeshFE(m, 2);

    th  = linspace(0.0, 2.0*pi, Nth+1);
    th  = th(1:end-1);
    r   = linspace(1.0, 2.0, Nr);
    dth = 2.0*pi / Nth;
    dr  = (2.0 - 1.0) / (Nr - 1);
    N   = Nth * Nr;

    x_node = zeros(N, 1);
    y_node = zeros(N, 1);
    for i = 1:Nth
        for j = 1:Nr
            k = (i-1)*Nr + j;
            x_node(k) = r(j) * cos(th(i));
            y_node(k) = r(j) * sin(th(i));
        end
    end

    Ne  = Nth * (Nr - 1);
    nec = zeros(Ne, 4);
    e = 0;
    for i = 1:Nth
        if i == Nth
            i_next = 1;
        else
            i_next = i + 1;
        end
        for j = 1:(Nr - 1)
            e = e + 1;
            nec(e, 1) = (i-1)*Nr + j;
            nec(e, 2) = (i_next-1)*Nr + j;
            nec(e, 3) = (i_next-1)*Nr + (j+1);
            nec(e, 4) = (i-1)*Nr + (j+1);
        end
    end

    nnz_est  = Ne * 16;
    row_list = zeros(nnz_est, 1);
    col_list = zeros(nnz_est, 1);
    val_list = zeros(nnz_est, 1);
    idx_ptr  = 0;
    b = zeros(N, 1);

    for e = 1:Ne
        nodes = nec(e, :);
        xe = x_node(nodes);
        ye = y_node(nodes);
        Ke = zeros(4, 4);

        for ig = 1:2
            for jg = 1:2
                xi  = gp_fe(ig);
                eta = gp_fe(jg);
                wq  = gw_fe(ig) * gw_fe(jg);

                dN_dxi  = 0.25 * [-(1-eta),  (1-eta), (1+eta), -(1+eta)];
                dN_deta = 0.25 * [-(1-xi),  -(1+xi),  (1+xi),  (1-xi)];

                J11 = sum(dN_dxi  .* xe.');
                J12 = sum(dN_dxi  .* ye.');
                J21 = sum(dN_deta .* xe.');
                J22 = sum(dN_deta .* ye.');
                detJ = J11*J22 - J12*J21;

                dN_dx = ( J22*dN_dxi - J12*dN_deta) / detJ;
                dN_dy = (-J21*dN_dxi + J11*dN_deta) / detJ;

                Ke = Ke + (dN_dx.'*dN_dx + dN_dy.'*dN_dy) * detJ * wq;
            end
        end

        for a = 1:4
            for c = 1:4
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = nodes(a);
                col_list(idx_ptr) = nodes(c);
                val_list(idx_ptr) = Ke(a, c);
            end
        end
    end
    row_list = row_list(1:idx_ptr);
    col_list = col_list(1:idx_ptr);
    val_list = val_list(1:idx_ptr);

    dirichlet = false(N, 1);
    for i = 1:Nth
        k = (i-1)*Nr + 1;
        dirichlet(k) = true;
        b(k) = 0.0;
        k = (i-1)*Nr + Nr;
        dirichlet(k) = true;
        b(k) = 1.5 * sin(th(i));
    end

    keep = ~dirichlet(row_list);
    row_list = row_list(keep);
    col_list = col_list(keep);
    val_list = val_list(keep);
    dir_idx  = find(dirichlet);
    row_list = [row_list; dir_idx];
    col_list = [col_list; dir_idx];
    val_list = [val_list; ones(length(dir_idx), 1)];

    A  = sparse(row_list, col_list, val_list, N, N);
    u  = A \ b;
    u_2d = reshape(u, Nr, Nth).';

    u_exact = zeros(Nth, Nr);
    for i = 1:Nth
        for j = 1:Nr
            u_exact(i, j) = (r(j) - 1.0/r(j)) * sin(th(i));
        end
    end

    diff_uv = u_2d - u_exact;
    error   = norm(diff_uv(:)) / sqrt(N);

    errorsFE(m)      = error;
    delta_rFE(m)     = dr;
    delta_thetaFE(m) = dth;
end

p_rFE  = polyfit(log(delta_rFE),     log(errorsFE), 1);  slope_rFE  = p_rFE(1);
p_thFE = polyfit(log(delta_thetaFE), log(errorsFE), 1);  slope_thFE = p_thFE(1);

% ============================================================
% Part 2: Vertex-centered median-dual FVM with P1 triangular elements (Gmsh unstructured)
% ============================================================

target_h = [0.057, 0.028, 0.014];                                           % Target gmsh sizes giving ~3300, ~13000, ~52000 nodes

n_h2       = length(target_h);
errors2    = zeros(n_h2, 1);
h2         = zeros(n_h2, 1);
N_nodes2   = zeros(n_h2, 1);
N_tri2     = zeros(n_h2, 1);
mesh_data2 = cell(n_h2, 1);                                                 % Cache (x_node, y_node, tri) for visualization
mesh_sol2  = cell(n_h2, 1);                                                 % Cache numerical solution at each mesh
mesh_err2  = cell(n_h2, 1);                                                 % Cache pointwise error at each mesh

gmsh.initialize();                                                          % Start Gmsh (requires Gmsh MATLAB SDK on path)
gmsh.option.setNumber('General.Terminal', 0);

for m = 1:n_h2

    h_target = target_h(m);

    gmsh.clear();
    gmsh.model.add(sprintf('annulus_tri_%d', m));
    outer = gmsh.model.occ.addDisk(0, 0, 0, 2.0, 2.0);                      % Outer disk of radius 2
    inner = gmsh.model.occ.addDisk(0, 0, 0, 1.0, 1.0);                      % Inner disk of radius 1
    gmsh.model.occ.cut([2, outer], [2, inner]);                             % Annulus = outer disk minus inner disk
    gmsh.model.occ.synchronize();

    gmsh.option.setNumber('Mesh.CharacteristicLengthMin', h_target);
    gmsh.option.setNumber('Mesh.CharacteristicLengthMax', h_target);
    gmsh.option.setNumber('Mesh.RecombineAll', 0);                          % Keep triangles
    gmsh.option.setNumber('Mesh.ElementOrder', 1);                          % Linear P1 triangles
    gmsh.option.setNumber('Mesh.Algorithm', 6);                             % Frontal-Delaunay
    gmsh.model.mesh.generate(2);

    [node_tags, node_coords, ~] = gmsh.model.mesh.getNodes();
    node_coords = reshape(node_coords, 3, []).';                            % Reshape to (N, 3)
    N = length(node_tags);
    tag_to_idx = containers.Map('KeyType', 'int64', 'ValueType', 'int64');
    for i = 1:N
        tag_to_idx(int64(node_tags(i))) = int64(i);
    end
    x_node = node_coords(:, 1);
    y_node = node_coords(:, 2);

    [elem_types, elem_tags_c, elem_node_tags_c] = gmsh.model.mesh.getElements(2);
    tri = [];
    for t = 1:length(elem_types)
        if elem_types(t) == 2                                               % 3-node triangle element type in Gmsh
            nds = elem_node_tags_c{t};
            arr = reshape(nds, 3, []).';
            tri_block = zeros(size(arr));
            for r_i = 1:size(arr, 1)
                for c_i = 1:3
                    tri_block(r_i, c_i) = tag_to_idx(int64(arr(r_i, c_i)));
                end
            end
            tri = [tri; tri_block];
        end
    end
    Ne = size(tri, 1);
    if Ne == 0
        error('Gmsh did not generate any 3-node P1 triangles.');
    end

    nnz_est  = Ne * 3 * 3 * 2;
    row_list = zeros(nnz_est, 1);
    col_list = zeros(nnz_est, 1);
    val_list = zeros(nnz_est, 1);
    idx_ptr  = 0;
    b = zeros(N, 1);

    for e = 1:Ne                                                            % Loop over all triangles
        nodes = tri(e, :);                                                  % Global node indices of this triangle
        xe = x_node(nodes);                                                 % x-coords of the 3 triangle vertices
        ye = y_node(nodes);                                                 % y-coords of the 3 triangle vertices

        AT2 = (xe(2)-xe(1))*(ye(3)-ye(1)) - (xe(3)-xe(1))*(ye(2)-ye(1));    % 2*A_T (signed)

        dN_dx = [(ye(2)-ye(3)), (ye(3)-ye(1)), (ye(1)-ye(2))] / AT2;        % Constant grad N_a (x-component)
        dN_dy = [(xe(3)-xe(2)), (xe(1)-xe(3)), (xe(2)-xe(1))] / AT2;        % Constant grad N_a (y-component)

        cx = (xe(1) + xe(2) + xe(3)) / 3.0;                                 % Triangle centroid x
        cy = (ye(1) + ye(2) + ye(3)) / 3.0;                                 % Triangle centroid y

        mx = zeros(3, 1);
        my = zeros(3, 1);
        mx(1) = 0.5*(xe(1) + xe(2)); my(1) = 0.5*(ye(1) + ye(2));           % m_1 midpoint of edge v_1 -> v_2
        mx(2) = 0.5*(xe(2) + xe(3)); my(2) = 0.5*(ye(2) + ye(3));           % m_2 midpoint of edge v_2 -> v_3
        mx(3) = 0.5*(xe(3) + xe(1)); my(3) = 0.5*(ye(3) + ye(1));           % m_3 midpoint of edge v_3 -> v_1

        for s = 1:3                                                         % Loop over 3 internal sub-CV segments (m_s -> c)
            dx_seg = cx - mx(s);
            dy_seg = cy - my(s);
            n_x = dy_seg;                                                   % 90 deg clockwise rotation -> outward normal area x
            n_y = -dx_seg;

            v_left  = s;
            v_right = mod(s, 3) + 1;

            for a = 1:3                                                     % Loop over 3 P1 shape functions
                flux_coeff = dN_dx(a)*n_x + dN_dy(a)*n_y;                   % Coefficient (grad N_a) . n_area (exact for P1)
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = nodes(v_left);  col_list(idx_ptr) = nodes(a); val_list(idx_ptr) =  flux_coeff;
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = nodes(v_right); col_list(idx_ptr) = nodes(a); val_list(idx_ptr) = -flux_coeff;
            end
        end
    end
    row_list = row_list(1:idx_ptr);
    col_list = col_list(1:idx_ptr);
    val_list = val_list(1:idx_ptr);

    r_at_node  = sqrt(x_node.^2 + y_node.^2);                               % r = sqrt(x^2 + y^2) at every node
    th_at_node = atan2(y_node, x_node);                                     % theta at every node, in (-pi, pi]
    tol = 1e-6;
    on_inner = abs(r_at_node - 1.0) < tol;
    on_outer = abs(r_at_node - 2.0) < tol;

    dirichlet = false(N, 1);
    for k = 1:N
        if on_inner(k)
            dirichlet(k) = true;
            b(k) = 0.0;
        elseif on_outer(k)
            dirichlet(k) = true;
            b(k) = 1.5 * sin(th_at_node(k));
        end
    end

    keep = ~dirichlet(row_list);
    row_list = row_list(keep);
    col_list = col_list(keep);
    val_list = val_list(keep);
    dir_idx  = find(dirichlet);
    row_list = [row_list; dir_idx];
    col_list = [col_list; dir_idx];
    val_list = [val_list; ones(length(dir_idx), 1)];

    A  = sparse(row_list, col_list, val_list, N, N);
    u  = A \ b;                                                             % Solve A*u = b (numerical solution at every node)

    u_exact = (r_at_node - 1.0./r_at_node) .* sin(th_at_node);              % Exact: u = (r - 1/r)*sin(theta)

    error_val = norm(u - u_exact) / sqrt(N);                                % L2 error normalised by sqrt(N)

    edge_lens = zeros(Ne*3, 1);                                             % Collect all triangle edge lengths
    idx = 0;
    edges_pairs = [1 2; 2 3; 3 1];
    for e = 1:Ne
        nds = tri(e, :);
        for kk = 1:3
            a = edges_pairs(kk, 1); c = edges_pairs(kk, 2);
            dx = x_node(nds(a)) - x_node(nds(c));
            dy = y_node(nds(a)) - y_node(nds(c));
            idx = idx + 1;
            edge_lens(idx) = sqrt(dx*dx + dy*dy);
        end
    end
    h_mean = mean(edge_lens);                                               % Mean edge length (effective h)

    errors2(m)    = error_val;
    h2(m)         = h_mean;
    N_nodes2(m)   = N;
    N_tri2(m)     = Ne;
    mesh_data2{m} = {x_node, y_node, tri};
    mesh_sol2{m}  = u;
    mesh_err2{m}  = u - u_exact;
end

gmsh.finalize();                                                            % End Gmsh

p_h2 = polyfit(log(h2), log(errors2), 1);  slope_h2 = p_h2(1);

% ============================================================
% P1 triangular FEM (Galerkin, unstructured) with 3-point Gauss quadrature (degree-2 exact)
% Uses the SAME triangle meshes generated for FVM P1 - fair head-to-head with FVM P1
% ============================================================

errorsFE_P1 = zeros(n_h2, 1);

gp_tri_xi  = [0.5,     0.5,     0.0];                                       % 3-point Gauss on triangle: edge midpoints (degree-2 exact)
gp_tri_eta = [0.0,     0.5,     0.5];
gw_tri     = [1.0/6.0, 1.0/6.0, 1.0/6.0];                                   % Weights (sum = 1/2 = reference area)

for m = 1:n_h2

    md = mesh_data2{m};
    x_node = md{1};
    y_node = md{2};
    tri    = md{3};
    N  = length(x_node);
    Ne = size(tri, 1);

    nnz_est  = Ne * 9;
    row_list = zeros(nnz_est, 1);
    col_list = zeros(nnz_est, 1);
    val_list = zeros(nnz_est, 1);
    idx_ptr  = 0;
    b = zeros(N, 1);

    for e = 1:Ne                                                            % Loop over all triangles
        nodes = tri(e, :);
        xe = x_node(nodes);
        ye = y_node(nodes);
        Ke = zeros(3, 3);

        dN_dxi_ref  = [-1.0, 1.0, 0.0];                                     % dN_a/dxi for P1 shape functions (constant)
        dN_deta_ref = [-1.0, 0.0, 1.0];                                     % dN_a/deta for P1 shape functions (constant)

        J11 = xe(2) - xe(1);                                                % Jacobian dx/dxi (constant on triangle)
        J12 = ye(2) - ye(1);
        J21 = xe(3) - xe(1);
        J22 = ye(3) - ye(1);
        detJ = J11*J22 - J12*J21;                                           % 2*A_T (signed)

        dN_dx = ( J22*dN_dxi_ref - J12*dN_deta_ref) / detJ;
        dN_dy = (-J21*dN_dxi_ref + J11*dN_deta_ref) / detJ;

        for q = 1:3                                                         % Loop over 3 Gauss points (degree-2 exact)
            wq = gw_tri(q);
            Ke = Ke + (dN_dx.'*dN_dx + dN_dy.'*dN_dy) * abs(detJ) * wq;
        end

        for a = 1:3
            for c = 1:3
                idx_ptr = idx_ptr + 1;
                row_list(idx_ptr) = nodes(a);
                col_list(idx_ptr) = nodes(c);
                val_list(idx_ptr) = Ke(a, c);
            end
        end
    end
    row_list = row_list(1:idx_ptr);
    col_list = col_list(1:idx_ptr);
    val_list = val_list(1:idx_ptr);

    r_at_node  = sqrt(x_node.^2 + y_node.^2);
    th_at_node = atan2(y_node, x_node);
    tol = 1e-6;
    on_inner = abs(r_at_node - 1.0) < tol;
    on_outer = abs(r_at_node - 2.0) < tol;

    dirichlet = false(N, 1);
    for k = 1:N
        if on_inner(k)
            dirichlet(k) = true;
            b(k) = 0.0;
        elseif on_outer(k)
            dirichlet(k) = true;
            b(k) = 1.5 * sin(th_at_node(k));
        end
    end

    keep = ~dirichlet(row_list);
    row_list = row_list(keep);
    col_list = col_list(keep);
    val_list = val_list(keep);
    dir_idx  = find(dirichlet);
    row_list = [row_list; dir_idx];
    col_list = [col_list; dir_idx];
    val_list = [val_list; ones(length(dir_idx), 1)];

    A  = sparse(row_list, col_list, val_list, N, N);
    u  = A \ b;

    u_exact = (r_at_node - 1.0./r_at_node) .* sin(th_at_node);

    errorsFE_P1(m) = norm(u - u_exact) / sqrt(N);
end

p_h_FE_P1 = polyfit(log(h2), log(errorsFE_P1), 1);  slope_h_FE_P1 = p_h_FE_P1(1);

% ============================================================
% Print convergence tables
% ============================================================

fprintf('=== Table 1: Q1 quadrilateral FVM (vertex-centered median-dual, structured) ===\n');
fprintf('%-15s %-12s %-12s %-12s %-10s %-10s\n', 'Mesh', 'dr', 'dtheta', 'Error', 'Rate_r', 'Rate_th');
for m = 1:n_mesh1
    mesh_str = sprintf('%d x %d', Mesh1(m,1), Mesh1(m,2));
    if m == 1
        rate_r_str  = '---';
        rate_th_str = '---';
    else
        rate_r_val  = log(errors1(m-1)/errors1(m)) / log(delta_r1(m-1)/delta_r1(m));
        rate_th_val = log(errors1(m-1)/errors1(m)) / log(delta_theta1(m-1)/delta_theta1(m));
        rate_r_str  = sprintf('%.2f', rate_r_val);
        rate_th_str = sprintf('%.2f', rate_th_val);
    end
    fprintf('%-15s %-12.6f %-12.6f %-12.4e %-10s %-10s\n', mesh_str, delta_r1(m), delta_theta1(m), errors1(m), rate_r_str, rate_th_str);
end
fprintf('  Overall convergence order (dr)     : %.2f\n', slope_r1);
fprintf('  Overall convergence order (dtheta) : %.2f\n', slope_th1);

fprintf('\n=== Table 2: P1 triangular FVM (vertex-centered median-dual, unstructured Gmsh) ===\n');
fprintf('%-10s %-12s %-12s %-12s %-10s\n', 'Nodes', 'Triangles', 'h_mean', 'Error', 'Rate_h');
for m = 1:n_h2
    if m == 1
        rate_h_str = '---';
    else
        rate_h_val = log(errors2(m-1)/errors2(m)) / log(h2(m-1)/h2(m));
        rate_h_str = sprintf('%.2f', rate_h_val);
    end
    fprintf('%-10d %-12d %-12.6f %-12.4e %-10s\n', N_nodes2(m), N_tri2(m), h2(m), errors2(m), rate_h_str);
end
fprintf('  Overall convergence order (h) : %.2f\n', slope_h2);

fprintf('\n=== Table 3: P1 triangular FEM (Galerkin, unstructured Gmsh, 3-point Gauss, degree-2 exact) ===\n');
fprintf('%-10s %-12s %-12s %-12s %-10s\n', 'Nodes', 'Triangles', 'h_mean', 'Error', 'Rate_h');
for m = 1:n_h2
    if m == 1
        rate_h_str = '---';
    else
        rate_h_val = log(errorsFE_P1(m-1)/errorsFE_P1(m)) / log(h2(m-1)/h2(m));
        rate_h_str = sprintf('%.2f', rate_h_val);
    end
    fprintf('%-10d %-12d %-12.6f %-12.4e %-10s\n', N_nodes2(m), N_tri2(m), h2(m), errorsFE_P1(m), rate_h_str);
end
fprintf('  Overall convergence order (h) : %.2f\n', slope_h_FE_P1);

fprintf('\n=== Table 3b: Unstructured FVM P1 vs FEM P1 (head-to-head on identical Gmsh triangle meshes) ===\n');
fprintf('%-10s %-12s %-16s %-16s %-14s\n', 'Nodes', 'h_mean', 'FVM P1 error', 'FEM P1 error', '|diff|');
for m = 1:n_h2
    fprintf('%-10d %-12.6f %-16.4e %-16.4e %-14.4e\n', N_nodes2(m), h2(m), errors2(m), errorsFE_P1(m), abs(errors2(m) - errorsFE_P1(m)));
end
fprintf('  FVM P1 slope (h) : %.2f    FEM P1 slope (h) : %.2f\n', slope_h2, slope_h_FE_P1);

fprintf('\n=== Table 4: Finite Difference Method (5-point central, polar coords) ===\n');
fprintf('%-15s %-12s %-12s %-12s %-10s %-10s\n', 'Mesh', 'dr', 'dtheta', 'Error', 'Rate_r', 'Rate_th');
for m = 1:n_meshFD
    mesh_str = sprintf('%d x %d', MeshFD(m,1), MeshFD(m,2));
    if m == 1
        rate_r_str  = '---';
        rate_th_str = '---';
    else
        rate_r_val  = log(errorsFD(m-1)/errorsFD(m)) / log(delta_rFD(m-1)/delta_rFD(m));
        rate_th_val = log(errorsFD(m-1)/errorsFD(m)) / log(delta_thetaFD(m-1)/delta_thetaFD(m));
        rate_r_str  = sprintf('%.2f', rate_r_val);
        rate_th_str = sprintf('%.2f', rate_th_val);
    end
    fprintf('%-15s %-12.6f %-12.6f %-12.4e %-10s %-10s\n', mesh_str, delta_rFD(m), delta_thetaFD(m), errorsFD(m), rate_r_str, rate_th_str);
end
fprintf('  Overall convergence order (dr)     : %.2f\n', slope_rFD);
fprintf('  Overall convergence order (dtheta) : %.2f\n', slope_thFD);

fprintf('\n=== Table 5: Finite Element Method (Q1, structured, 2x2 Gauss) ===\n');
fprintf('%-15s %-12s %-12s %-12s %-10s %-10s\n', 'Mesh', 'dr', 'dtheta', 'Error', 'Rate_r', 'Rate_th');
for m = 1:n_meshFE
    mesh_str = sprintf('%d x %d', MeshFE(m,1), MeshFE(m,2));
    if m == 1
        rate_r_str  = '---';
        rate_th_str = '---';
    else
        rate_r_val  = log(errorsFE(m-1)/errorsFE(m)) / log(delta_rFE(m-1)/delta_rFE(m));
        rate_th_val = log(errorsFE(m-1)/errorsFE(m)) / log(delta_thetaFE(m-1)/delta_thetaFE(m));
        rate_r_str  = sprintf('%.2f', rate_r_val);
        rate_th_str = sprintf('%.2f', rate_th_val);
    end
    fprintf('%-15s %-12.6f %-12.6f %-12.4e %-10s %-10s\n', mesh_str, delta_rFE(m), delta_thetaFE(m), errorsFE(m), rate_r_str, rate_th_str);
end
fprintf('  Overall convergence order (dr)     : %.2f\n', slope_rFE);
fprintf('  Overall convergence order (dtheta) : %.2f\n', slope_thFE);

fprintf('\n=== Table 6: Combined comparison (all five methods) ===\n');
fprintf('%-10s %-14s %-14s %-16s %-14s %-14s\n', 'Mesh', 'FVM Q1', 'FVM P1', 'FEM P1 unstr', 'FDM', 'FEM Q1');
for m = 1:n_mesh1
    mesh_str = sprintf('%dx%d', Mesh1(m,1), Mesh1(m,2));
    fprintf('%-10s %-14.4e %-14.4e %-16.4e %-14.4e %-14.4e\n', mesh_str, errors1(m), errors2(m), errorsFE_P1(m), errorsFD(m), errorsFE(m));
end
fprintf('%-10s %-14.2f %-14.2f %-16.2f %-14.2f %-14.2f\n', 'Slope', slope_r1, slope_h2, slope_h_FE_P1, slope_rFD, slope_rFE);

% ============================================================
% Convergence plots
% ============================================================

figure;
loglog(delta_r1, errors1, 'bo-', 'LineWidth', 1.2, 'MarkerSize', 7); hold on;
c_ref = errors1(1) / delta_r1(1)^2;
loglog(delta_r1, c_ref * delta_r1.^2, 'k--', 'LineWidth', 0.8);
xlabel('\Delta r'); ylabel('Error');
title(sprintf('FVM Q1 (median-dual) - Convergence vs \\Deltar  (slope = %.2f)', slope_r1));
legend('FVM Q1 (median-dual)', 'O(\Delta r^2)', 'Location', 'northwest');
grid on; grid minor;
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_q1_convergence_dr.png', 'Resolution', 200);

figure;
loglog(delta_theta1, errors1, 'bo-', 'LineWidth', 1.2, 'MarkerSize', 7); hold on;
c_ref = errors1(1) / delta_theta1(1)^2;
loglog(delta_theta1, c_ref * delta_theta1.^2, 'k--', 'LineWidth', 0.8);
xlabel('\Delta \theta'); ylabel('Error');
title(sprintf('FVM Q1 (median-dual) - Convergence vs \\Delta\\theta  (slope = %.2f)', slope_th1));
legend('FVM Q1 (median-dual)', 'O(\Delta \theta^2)', 'Location', 'northwest');
grid on; grid minor;
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_q1_convergence_dtheta.png', 'Resolution', 200);

figure;
loglog(h2, errors2, 'mo-', 'LineWidth', 1.2, 'MarkerSize', 7); hold on;
c_ref = errors2(1) / h2(1)^2;
loglog(h2, c_ref * h2.^2, 'k--', 'LineWidth', 0.8);
xlabel('h_{mean}'); ylabel('Error');
title(sprintf('FVM P1 (unstructured) - Convergence vs h_{mean}  (slope = %.2f)', slope_h2));
legend('FVM P1 (median-dual)', 'O(h^2)', 'Location', 'northwest');
grid on; grid minor;
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_p1_convergence_h.png', 'Resolution', 200);

figure;
loglog(h2, errors2,     'mo-',  'LineWidth', 1.2, 'MarkerSize', 9); hold on;
loglog(h2, errorsFE_P1, 'cs--', 'LineWidth', 1.0, 'MarkerSize', 6);
c_ref = errors2(1) / h2(1)^2;
loglog(h2, c_ref * h2.^2, 'k--', 'LineWidth', 0.8);
xlabel('h_{mean}'); ylabel('Error');
title('Unstructured Comparison: FVM P1 (median-dual) vs FEM P1 (Galerkin, 3-pt Gauss)');
legend(sprintf('FVM P1 (median-dual)  slope = %.2f', slope_h2), ...
       sprintf('FEM P1 (Galerkin)     slope = %.2f', slope_h_FE_P1), ...
       'O(h^2)', 'Location', 'northwest');
grid on; grid minor;
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_unstructured_fvm_vs_fem.png', 'Resolution', 200);

figure;
loglog(delta_r1,  errors1,    'bo-', 'LineWidth', 1.2); hold on;
loglog(h2,        errors2,    'mD-', 'LineWidth', 1.2);
loglog(h2,        errorsFE_P1,'cs-', 'LineWidth', 1.2);
loglog(delta_rFD, errorsFD,   'rs-', 'LineWidth', 1.2);
loglog(delta_rFE, errorsFE,   'g^-', 'LineWidth', 1.2);
c_ref = errors1(1) / delta_r1(1)^2;
loglog(delta_r1, c_ref * delta_r1.^2, 'k--', 'LineWidth', 0.8);
xlabel('h (mesh size: \Delta r or h_{mean})'); ylabel('Error');
title('Convergence Comparison: FVM Q1 vs FVM P1 vs FEM P1 vs FDM vs FEM Q1');
legend(sprintf('FVM Q1 structured  (slope = %.2f)', slope_r1), ...
       sprintf('FVM P1 unstructured (slope = %.2f)', slope_h2), ...
       sprintf('FEM P1 unstructured (slope = %.2f)', slope_h_FE_P1), ...
       sprintf('FDM structured      (slope = %.2f)', slope_rFD), ...
       sprintf('FEM Q1 structured   (slope = %.2f)', slope_rFE), ...
       'O(h^2)', 'Location', 'northwest');
grid on; grid minor;
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_combined_convergence.png', 'Resolution', 200);

% ============================================================
% Mesh visualizations
% ============================================================

figure('Position', [100, 100, 1800, 600]);
for idx = 1:n_mesh1
    Nth = Mesh1(idx, 1);
    Nr  = Mesh1(idx, 2);
    th_loc = linspace(0.0, 2.0*pi, Nth+1); th_loc = th_loc(1:end-1);
    r_loc  = linspace(1.0, 2.0, Nr);
    Xg = zeros(Nth+1, Nr);
    Yg = zeros(Nth+1, Nr);
    for i = 1:Nth
        for j = 1:Nr
            Xg(i, j) = r_loc(j) * cos(th_loc(i));
            Yg(i, j) = r_loc(j) * sin(th_loc(i));
        end
    end
    Xg(Nth+1, :) = Xg(1, :);
    Yg(Nth+1, :) = Yg(1, :);

    subplot(1, 3, idx);
    if Nth <= 81
        lw = 0.6;
    elseif Nth <= 161
        lw = 0.3;
    else
        lw = 0.15;
    end
    for j = 1:Nr
        plot(Xg(:, j), Yg(:, j), 'b-', 'LineWidth', lw); hold on;
    end
    for i = 1:(Nth+1)
        plot(Xg(i, :), Yg(i, :), 'b-', 'LineWidth', lw);
    end
    axis equal;
    title(sprintf('FVM Q1 mesh: %dx%d  (%d elements)', Nth, Nr, Nth*(Nr-1)));
    xlabel('x'); ylabel('y');
end
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_q1_meshes.png', 'Resolution', 200);

figure('Position', [100, 100, 1800, 600]);
for idx = 1:n_h2
    md = mesh_data2{idx};
    x_node = md{1};
    y_node = md{2};
    tri    = md{3};
    if idx == 1
        lw_elem = 0.8;
    elseif idx == 2
        lw_elem = 0.4;
    else
        lw_elem = 0.2;
    end

    subplot(1, 3, idx);
    triplot(tri, x_node, y_node, 'm-', 'LineWidth', lw_elem);
    axis equal;
    title(sprintf('FVM P1: h=%g (%d tris, %d nodes)', target_h(idx), size(tri, 1), length(x_node)));
    xlabel('x'); ylabel('y');
end
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_p1_meshes.png', 'Resolution', 200);

% --- Individual high-res Q1 mesh plots ---
for idx = 1:n_mesh1
    Nth = Mesh1(idx, 1);
    Nr  = Mesh1(idx, 2);
    th_loc = linspace(0.0, 2.0*pi, Nth+1); th_loc = th_loc(1:end-1);
    r_loc  = linspace(1.0, 2.0, Nr);
    Xg = zeros(Nth+1, Nr);
    Yg = zeros(Nth+1, Nr);
    for i = 1:Nth
        for j = 1:Nr
            Xg(i, j) = r_loc(j) * cos(th_loc(i));
            Yg(i, j) = r_loc(j) * sin(th_loc(i));
        end
    end
    Xg(Nth+1, :) = Xg(1, :);
    Yg(Nth+1, :) = Yg(1, :);

    fig = figure('Position', [100, 100, 1600, 1600]);
    if Nth <= 81
        lw = 0.6;
    elseif Nth <= 161
        lw = 0.3;
    else
        lw = 0.15;
    end
    for j = 1:Nr
        plot(Xg(:, j), Yg(:, j), 'b-', 'LineWidth', lw); hold on;
    end
    for i = 1:(Nth+1)
        plot(Xg(i, :), Yg(i, :), 'b-', 'LineWidth', lw);
    end
    axis equal;
    title(sprintf('FVM Q1 mesh: %dx%d  (%d elements)', Nth, Nr, Nth*(Nr-1)), 'FontSize', 20);
    xlabel('x', 'FontSize', 16); ylabel('y', 'FontSize', 16);
    exportgraphics(gcf, sprintf('Figures_MATLAB_Project3/p3_fvm_q1_mesh_%dx%d.png', Nth, Nr), 'Resolution', 200);
    close(fig);
end

% --- Individual high-res P1 mesh plots ---
for idx = 1:n_h2
    md = mesh_data2{idx};
    x_node = md{1};
    y_node = md{2};
    tri    = md{3};
    if idx == 1
        lw_elem = 0.8;
    elseif idx == 2
        lw_elem = 0.4;
    else
        lw_elem = 0.2;
    end
    fig = figure('Position', [100, 100, 1600, 1600]);
    triplot(tri, x_node, y_node, 'm-', 'LineWidth', lw_elem);
    axis equal;
    title(sprintf('FVM P1: h=%g (%d tris, %d nodes)', target_h(idx), size(tri, 1), length(x_node)), 'FontSize', 20);
    xlabel('x', 'FontSize', 16); ylabel('y', 'FontSize', 16);
    exportgraphics(gcf, sprintf('Figures_MATLAB_Project3/p3_fvm_p1_mesh_h%g.png', target_h(idx)), 'Resolution', 200);
    close(fig);
end

% ============================================================
% Contour plots: numerical solution and pointwise error at finest mesh
% ============================================================

% FVM Q1 contour (finest structured mesh)
Nth_f = Mesh1(end, 1);
Nr_f  = Mesh1(end, 2);
X_q1  = zeros(Nth_f+1, Nr_f);
Y_q1  = zeros(Nth_f+1, Nr_f);
U_q1  = zeros(Nth_f+1, Nr_f);
E_q1  = zeros(Nth_f+1, Nr_f);
for i = 1:Nth_f
    for j = 1:Nr_f
        X_q1(i, j) = r_fvm_q1_finest(j) * cos(th_fvm_q1_finest(i));
        Y_q1(i, j) = r_fvm_q1_finest(j) * sin(th_fvm_q1_finest(i));
        U_q1(i, j) = u_fvm_q1_finest(i, j);
        E_q1(i, j) = err_fvm_q1_finest(i, j);
    end
end
X_q1(Nth_f+1, :) = X_q1(1, :);
Y_q1(Nth_f+1, :) = Y_q1(1, :);
U_q1(Nth_f+1, :) = U_q1(1, :);
E_q1(Nth_f+1, :) = E_q1(1, :);

figure;
contourf(X_q1, Y_q1, U_q1, 40, 'LineColor', 'none');
colorbar;
axis equal;
title(sprintf('FVM Q1 solution at %dx%d', Nth_f, Nr_f));
xlabel('x'); ylabel('y');
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_q1_solution.png', 'Resolution', 200);

figure;
contourf(X_q1, Y_q1, abs(E_q1), 40, 'LineColor', 'none');
colormap(hot);
colorbar;
axis equal;
title(sprintf('FVM Q1 absolute error at %dx%d', Nth_f, Nr_f));
xlabel('x'); ylabel('y');
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_q1_error.png', 'Resolution', 200);

% FVM P1 contour (finest unstructured mesh)
md = mesh_data2{end};
x_node = md{1};
y_node = md{2};
tri    = md{3};
u_p1_finest = mesh_sol2{end};
e_p1_finest = mesh_err2{end};

figure;
trisurf(tri, x_node, y_node, zeros(size(x_node)), u_p1_finest, 'EdgeColor', 'none');
view(2); colorbar; axis equal;
title(sprintf('FVM P1 solution at h=%g (%d nodes)', target_h(end), length(x_node)));
xlabel('x'); ylabel('y');
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_p1_solution.png', 'Resolution', 200);

figure;
trisurf(tri, x_node, y_node, zeros(size(x_node)), abs(e_p1_finest), 'EdgeColor', 'none');
view(2); colorbar; colormap(hot); axis equal;
title(sprintf('FVM P1 absolute error at h=%g (%d nodes)', target_h(end), length(x_node)));
xlabel('x'); ylabel('y');
exportgraphics(gcf, 'Figures_MATLAB_Project3/p3_fvm_p1_error.png', 'Resolution', 200);
