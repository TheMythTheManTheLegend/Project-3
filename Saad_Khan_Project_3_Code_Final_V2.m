% =========================================================================
% Project 3 - MATLAB version (mirror of 503251133_Saad_Khan_Project_3_Code_Final_V2.py)
% Two-dimensional Laplace equation on an annular domain r = [1, 2]
% Exact solution:  u(r,theta) = (r - 1/r) * sin(theta)
% Boundary conditions (Dirichlet): u(1,theta) = 0 ,  u(2,theta) = 1.5*sin(theta)
% Error metric:  Error = || u_ij - u_analytic ||_2 / sqrt(i_max * j_max)
%
% Structure (same as the Python V2 file): FVM parts first, then FDM, then FEM
%   Part 1: FVM Q1 structured (vertex-centered median-dual, quadrilateral)
%   Part 2: FVM P1 unstructured (vertex-centered median-dual, triangular, Gmsh)
%   Part 3: Finite Difference Method (5-point central, polar coords, structured)
%   Part 4: FEM Q1 structured (Galerkin, 2x2 Gauss quadrature)
%   Part 5: FEM P1 unstructured (Galerkin, 2nd order Gauss quadrature on triangle)
%
% Figures are saved to:  Figures_Matlab_Project3_V2   (separate from the Python folder)
%
% REQUIRES the standalone Gmsh executable (for Parts 2 & 5 unstructured meshing).
%   gmsh has NO official MATLAB API, so this code drives the gmsh.exe program
%   (writes a .geo, runs gmsh.exe -2, parses the .msh) - giving the SAME mesh as the Python run.
%   Download the standalone app (gmsh-x.x.x-Windows64.zip, NOT the -sdk) from https://gmsh.info ,
%   unzip it into this project folder. find_gmsh_exe() auto-detects it; or hard-code its path there.
% =========================================================================
clear; clc; close all;

outdir = 'Figures_Matlab_Project3_V2';                                      % Output folder for all MATLAB V2 figures
if ~exist(outdir,'dir'), mkdir(outdir); end

% =========================================================================
% Part 1: FVM Q1 structured (vertex-centered median-dual, quadrilateral)
% =========================================================================

Mesh_struct_Nth = [81, 161, 321];                                           % theta node counts (shared by FVM Q1, FDM, FEM Q1)
Mesh_struct_Nr  = [41,  81, 161];                                           % radial node counts
nMS = length(Mesh_struct_Nth);

errors_fvm_q1 = zeros(nMS,1);                                               % L2 error for each mesh
dr_fvm_q1     = zeros(nMS,1);                                               % Radial spacing for each mesh
dth_fvm_q1    = zeros(nMS,1);                                               % Angular spacing for each mesh

% Reference-coordinate midpoints of the 4 internal sub-CV segments (m_s -> centroid c)
% In (xi, eta): centroid = (0,0); m_1=(0,-1); m_2=(+1,0); m_3=(0,+1); m_4=(-1,0)
xi_seg  = [ 0.0,  0.5,  0.0, -0.5];                                         % xi at midpoint of segment s = 1,2,3,4
eta_seg = [-0.5,  0.0,  0.5,  0.0];                                         % eta at midpoint of segment s = 1,2,3,4

for m = 1:nMS
    Nth = Mesh_struct_Nth(m);
    Nr  = Mesh_struct_Nr(m);

    th  = linspace(0, 2*pi, Nth+1); th(end) = [];                           % Angular grid (periodic, drop repeated endpoint)
    r   = linspace(1, 2, Nr);                                               % Radial grid from r=1 to r=2
    dth = 2*pi / Nth;                                                       % Angular spacing
    dr  = (2 - 1) / (Nr - 1);                                              % Radial spacing
    N   = Nth * Nr;                                                         % Total number of nodes (unknowns)

    x_node = zeros(N,1); y_node = zeros(N,1);                               % Physical coordinates of each node
    for i = 1:Nth
        for j = 1:Nr
            k = (i-1)*Nr + j;                                               % Map (i, j) to global node index k
            x_node(k) = r(j)*cos(th(i));                                    % x = r*cos(theta)
            y_node(k) = r(j)*sin(th(i));                                    % y = r*sin(theta)
        end
    end

    Ne  = Nth * (Nr - 1);                                                   % Number of Q1 elements (periodic wrap in theta)
    nec = zeros(Ne,4); e = 0;                                               % Element connectivity table
    for i = 1:Nth
        i_next = mod(i, Nth) + 1;                                           % Periodic next theta column
        for j = 1:Nr-1
            e = e + 1;
            nec(e,:) = [(i-1)*Nr+j, (i_next-1)*Nr+j, (i_next-1)*Nr+(j+1), (i-1)*Nr+(j+1)];
        end
    end

    nEnt = Ne*32;                                                           % 4 segments * 4 shape fns * 2 (left/right)
    row_a = zeros(nEnt,1); col_a = zeros(nEnt,1); val_a = zeros(nEnt,1);
    idx = 0; b = zeros(N,1);

    for e = 1:Ne
        nodes = nec(e,:);                                                   % Global node indices of this element
        xe = x_node(nodes);  ye = y_node(nodes);                           % 4x1 vertex coordinates

        cx = 0.25*sum(xe);  cy = 0.25*sum(ye);                             % Element centroid in physical space

        mx = zeros(1,4); my = zeros(1,4);                                  % Edge midpoints (m_1..m_4)
        mx(1) = 0.5*(xe(1)+xe(2)); my(1) = 0.5*(ye(1)+ye(2));             % edge v1 -> v2
        mx(2) = 0.5*(xe(2)+xe(3)); my(2) = 0.5*(ye(2)+ye(3));             % edge v2 -> v3
        mx(3) = 0.5*(xe(3)+xe(4)); my(3) = 0.5*(ye(3)+ye(4));             % edge v3 -> v4
        mx(4) = 0.5*(xe(4)+xe(1)); my(4) = 0.5*(ye(4)+ye(1));             % edge v4 -> v1

        for s = 1:4                                                        % Loop over 4 internal sub-CV segments (m_s -> c)
            xi  = xi_seg(s);  eta = eta_seg(s);                            % Reference coords at segment midpoint

            dN_dxi  = 0.25*[-(1-eta), (1-eta), (1+eta), -(1+eta)];        % dN_a/dxi at (xi, eta)
            dN_deta = 0.25*[-(1-xi), -(1+xi), (1+xi), (1-xi)];            % dN_a/deta at (xi, eta)

            J11 = dN_dxi*xe;  J12 = dN_dxi*ye;                            % Jacobian dx/dxi, dy/dxi
            J21 = dN_deta*xe; J22 = dN_deta*ye;                           % Jacobian dx/deta, dy/deta
            detJ = J11*J22 - J12*J21;                                     % Determinant of the Jacobian

            dN_dx = ( J22*dN_dxi - J12*dN_deta)/detJ;                     % Shape function derivatives w.r.t. x
            dN_dy = (-J21*dN_dxi + J11*dN_deta)/detJ;                     % Shape function derivatives w.r.t. y

            dx_seg = cx - mx(s);  dy_seg = cy - my(s);                    % Segment tangent: from m_s toward c
            n_x =  dy_seg;  n_y = -dx_seg;                                % 90 deg clockwise rotation -> outward normal area

            v_left  = s;                                                  % SCV to the left of the m_s -> c traversal
            v_right = mod(s,4) + 1;                                       % SCV to the right of the m_s -> c traversal

            for a = 1:4
                fc = dN_dx(a)*n_x + dN_dy(a)*n_y;                         % Coefficient (grad N_a) . n_area
                idx = idx+1; row_a(idx)=nodes(v_left);  col_a(idx)=nodes(a); val_a(idx)= fc;
                idx = idx+1; row_a(idx)=nodes(v_right); col_a(idx)=nodes(a); val_a(idx)=-fc;
            end
        end
    end

    dirichlet = false(N,1);                                                % Boolean mask of Dirichlet nodes
    for i = 1:Nth
        k = (i-1)*Nr + 1;   dirichlet(k) = true; b(k) = 0;                % Inner wall r = 1 : u = 0
        k = (i-1)*Nr + Nr;  dirichlet(k) = true; b(k) = 1.5*sin(th(i));   % Outer wall r = 2 : u = 1.5*sin(theta)
    end

    keep = ~dirichlet(row_a(1:idx));                                       % Keep only entries whose row is NOT Dirichlet
    rf = row_a(keep); cf = col_a(keep); vf = val_a(keep);
    di = find(dirichlet);
    rf = [rf; di]; cf = [cf; di]; vf = [vf; ones(length(di),1)];          % Append identity rows for Dirichlet nodes

    A = sparse(rf, cf, vf, N, N);                                          % Build sparse matrix A
    u = A \ b;                                                             % Solve A*u = b
    u = reshape(u, Nr, Nth)';                                              % Reshape to (Nth, Nr)

    u_exact = zeros(Nth,Nr);
    for i = 1:Nth
        for j = 1:Nr
            u_exact(i,j) = (r(j) - 1/r(j))*sin(th(i));                     % Exact: u = (r - 1/r)*sin(theta)
        end
    end

    errors_fvm_q1(m) = norm(u(:) - u_exact(:)) / sqrt(N);                  % L2 error normalised by sqrt(N)
    dr_fvm_q1(m)  = dr;
    dth_fvm_q1(m) = dth;
end

p = polyfit(log(dr_fvm_q1),  log(errors_fvm_q1), 1); slope_r_fvm_q1  = p(1);% Convergence order w.r.t. dr
p = polyfit(log(dth_fvm_q1), log(errors_fvm_q1), 1); slope_th_fvm_q1 = p(1);% Convergence order w.r.t. dtheta

% =========================================================================
% Part 2: FVM P1 unstructured (vertex-centered median-dual, triangular)
% =========================================================================

target_h_tri = [0.057, 0.028, 0.014];                                       % Target gmsh sizes (~3300, ~13000, ~52000 nodes)
nHT = length(target_h_tri);

errors_fvm_p1 = zeros(nHT,1);                                               % L2 error for each triangular mesh (FVM P1)
h_tri         = zeros(nHT,1);                                               % Mean triangle edge length per mesh
N_nodes_tri   = zeros(nHT,1);                                               % Total node count per triangular mesh
N_elem_tri    = zeros(nHT,1);                                               % Total triangle count per mesh
mesh_data_tri = cell(nHT,1);                                                % Cache mesh for visualization and FEM P1 reuse

gmsh_exe = find_gmsh_exe();                                                 % Locate a runnable standalone gmsh.exe (see local function)

for m = 1:nHT
    h_t = target_h_tri(m);

    [x_node, y_node, tri] = gmsh_annulus_mesh(gmsh_exe, h_t, m);            % Annulus P1 triangle mesh via gmsh.exe (.geo -> .msh)
    N  = length(x_node);                                                   % Total number of nodes
    Ne = size(tri,1);                                                      % Number of triangles

    nEnt = Ne*18;                                                          % 3 segments * 3 shape fns * 2 (left/right)
    row_a = zeros(nEnt,1); col_a = zeros(nEnt,1); val_a = zeros(nEnt,1);
    idx = 0; b = zeros(N,1);

    for e = 1:Ne
        nodes = tri(e,:);                                                  % Global node indices of this triangle
        xe = x_node(nodes);  ye = y_node(nodes);                          % 3x1 vertex coordinates

        AT2 = (xe(2)-xe(1))*(ye(3)-ye(1)) - (xe(3)-xe(1))*(ye(2)-ye(1));  % 2*A_T (signed area times 2)

        dN_dx = [(ye(2)-ye(3)), (ye(3)-ye(1)), (ye(1)-ye(2))]/AT2;        % Constant grad N_a (x-component)
        dN_dy = [(xe(3)-xe(2)), (xe(1)-xe(3)), (xe(2)-xe(1))]/AT2;        % Constant grad N_a (y-component)

        cx = sum(xe)/3;  cy = sum(ye)/3;                                  % Triangle centroid

        mx = zeros(1,3); my = zeros(1,3);                                 % Edge midpoints (m_1..m_3)
        mx(1) = 0.5*(xe(1)+xe(2)); my(1) = 0.5*(ye(1)+ye(2));            % edge v1 -> v2
        mx(2) = 0.5*(xe(2)+xe(3)); my(2) = 0.5*(ye(2)+ye(3));            % edge v2 -> v3
        mx(3) = 0.5*(xe(3)+xe(1)); my(3) = 0.5*(ye(3)+ye(1));            % edge v3 -> v1

        for s = 1:3                                                       % Loop over 3 internal sub-CV segments (m_s -> c)
            dx_seg = cx - mx(s);  dy_seg = cy - my(s);                   % Segment tangent: from m_s toward c
            n_x =  dy_seg;  n_y = -dx_seg;                               % 90 deg clockwise rotation -> outward normal area

            v_left  = s;                                                 % SCV to the left of the m_s -> c traversal
            v_right = mod(s,3) + 1;                                      % SCV to the right of the m_s -> c traversal

            for a = 1:3
                fc = dN_dx(a)*n_x + dN_dy(a)*n_y;                        % Coefficient (grad N_a) . n_area (exact for P1)
                idx = idx+1; row_a(idx)=nodes(v_left);  col_a(idx)=nodes(a); val_a(idx)= fc;
                idx = idx+1; row_a(idx)=nodes(v_right); col_a(idx)=nodes(a); val_a(idx)=-fc;
            end
        end
    end

    r_node  = sqrt(x_node.^2 + y_node.^2);                                 % r at every node
    th_node = atan2(y_node, x_node);                                       % theta at every node
    tol = 1e-6;
    on_inner = abs(r_node - 1) < tol;                                      % Inner-boundary nodes: r = 1
    on_outer = abs(r_node - 2) < tol;                                      % Outer-boundary nodes: r = 2

    dirichlet = false(N,1);
    for k = 1:N
        if on_inner(k)
            dirichlet(k) = true; b(k) = 0;                                 % u = 0 at the inner cylinder
        elseif on_outer(k)
            dirichlet(k) = true; b(k) = 1.5*sin(th_node(k));               % u = 1.5*sin(theta) at the outer wall
        end
    end

    keep = ~dirichlet(row_a(1:idx));
    rf = row_a(keep); cf = col_a(keep); vf = val_a(keep);
    di = find(dirichlet);
    rf = [rf; di]; cf = [cf; di]; vf = [vf; ones(length(di),1)];

    A = sparse(rf, cf, vf, N, N);
    u = A \ b;                                                             % Numerical solution at every node

    u_exact = (r_node - 1./r_node) .* sin(th_node);                        % Exact solution at every node

    errors_fvm_p1(m) = norm(u - u_exact) / sqrt(N);                        % L2 error normalised by sqrt(N)

    edge_lens = zeros(Ne*3,1); ec = 0;                                     % Collect all triangle edge lengths
    edges = [1 2; 2 3; 3 1];
    for e = 1:Ne
        nds = tri(e,:);
        for q = 1:3
            dx = x_node(nds(edges(q,1))) - x_node(nds(edges(q,2)));
            dy = y_node(nds(edges(q,1))) - y_node(nds(edges(q,2)));
            ec = ec+1; edge_lens(ec) = sqrt(dx^2 + dy^2);
        end
    end
    h_tri(m)       = mean(edge_lens);                                      % Mean edge length (effective h)
    errors_fvm_p1(m) = errors_fvm_p1(m);
    N_nodes_tri(m) = N;
    N_elem_tri(m)  = Ne;
    mesh_data_tri{m} = struct('x', x_node, 'y', y_node, 'tri', tri);       % Cache mesh for visualization and FEM P1 reuse
end

p = polyfit(log(h_tri), log(errors_fvm_p1), 1); slope_h_fvm_p1 = p(1);     % Convergence order w.r.t. h_mean

% =========================================================================
% Part 3: Finite Difference Method (5-point central, polar coords, structured)
% =========================================================================

errors_fdm = zeros(nMS,1);                                                  % L2 error for each mesh
dr_fdm     = zeros(nMS,1);                                                  % Radial spacing for each mesh
dth_fdm    = zeros(nMS,1);                                                  % Angular spacing for each mesh

for m = 1:nMS
    Nth = Mesh_struct_Nth(m);
    Nr  = Mesh_struct_Nr(m);

    r   = linspace(1, 2, Nr);                                              % Radial grid
    th  = linspace(0, 2*pi, Nth+1); th(end) = [];                          % Angular grid (periodic)
    d_r  = r(2) - r(1);                                                     % Radial spacing
    d_th = th(2) - th(1);                                                   % Angular spacing
    N    = Nth * Nr;

    nEnt = N*5;
    row_l = zeros(nEnt,1); col_l = zeros(nEnt,1); val_l = zeros(nEnt,1);
    idx = 0; b = zeros(N,1);

    for i = 1:Nth
        for j = 1:Nr
            k = (i-1)*Nr + j;

            if j == 1                                                      % Inner boundary at r = 1
                idx=idx+1; row_l(idx)=k; col_l(idx)=k; val_l(idx)=1; b(k)=0;
            elseif j == Nr                                                 % Outer boundary at r = 2
                idx=idx+1; row_l(idx)=k; col_l(idx)=k; val_l(idx)=1; b(k)=1.5*sin(th(i));
            else                                                           % Interior: 5-point Laplacian in polar coords
                rj  = r(j);
                aN  = (rj + d_r/2) / (rj * d_r^2);                         % Outward neighbour (j+1)
                aS  = (rj - d_r/2) / (rj * d_r^2);                         % Inward neighbour (j-1)
                aEW = 1 / (rj^2 * d_th^2);                                 % Both angular neighbours
                aC  = -(aN + aS + 2*aEW);                                  % Centre coefficient

                i_right = mod(i, Nth) + 1;
                i_left  = mod(i-2, Nth) + 1;

                cols = [(i-1)*Nr+(j+1), (i-1)*Nr+(j-1), (i_right-1)*Nr+j, (i_left-1)*Nr+j, k];
                vals = [aN, aS, aEW, aEW, aC];
                for q = 1:5
                    idx=idx+1; row_l(idx)=k; col_l(idx)=cols(q); val_l(idx)=vals(q);
                end
            end
        end
    end

    A = sparse(row_l(1:idx), col_l(1:idx), val_l(1:idx), N, N);
    u = A \ b;
    u = reshape(u, Nr, Nth)';

    u_exact = zeros(Nth,Nr);
    for i = 1:Nth
        for j = 1:Nr
            u_exact(i,j) = (r(j) - 1/r(j))*sin(th(i));
        end
    end

    errors_fdm(m) = norm(u(:) - u_exact(:)) / sqrt(N);
    dr_fdm(m)  = d_r;
    dth_fdm(m) = d_th;
end

p = polyfit(log(dr_fdm),  log(errors_fdm), 1); slope_r_fdm  = p(1);
p = polyfit(log(dth_fdm), log(errors_fdm), 1); slope_th_fdm = p(1);

% =========================================================================
% Part 4: FEM Q1 structured (Galerkin, 2x2 Gauss quadrature)
% =========================================================================

errors_fem_q1 = zeros(nMS,1);
dr_fem_q1     = zeros(nMS,1);
dth_fem_q1    = zeros(nMS,1);

gp_q1 = [-1/sqrt(3), 1/sqrt(3)];                                            % 2-point Gauss-Legendre points (degree-3 exact)
gw_q1 = [1, 1];                                                             % 2-point Gauss-Legendre weights

for m = 1:nMS
    Nth = Mesh_struct_Nth(m);
    Nr  = Mesh_struct_Nr(m);

    th  = linspace(0, 2*pi, Nth+1); th(end) = [];
    r   = linspace(1, 2, Nr);
    dth = 2*pi / Nth;
    dr  = (2 - 1) / (Nr - 1);
    N   = Nth * Nr;

    x_node = zeros(N,1); y_node = zeros(N,1);
    for i = 1:Nth
        for j = 1:Nr
            k = (i-1)*Nr + j;
            x_node(k) = r(j)*cos(th(i));
            y_node(k) = r(j)*sin(th(i));
        end
    end

    Ne  = Nth * (Nr - 1);
    nec = zeros(Ne,4); e = 0;
    for i = 1:Nth
        i_next = mod(i, Nth) + 1;
        for j = 1:Nr-1
            e = e + 1;
            nec(e,:) = [(i-1)*Nr+j, (i_next-1)*Nr+j, (i_next-1)*Nr+(j+1), (i-1)*Nr+(j+1)];
        end
    end

    nEnt = Ne*16;
    row_a = zeros(nEnt,1); col_a = zeros(nEnt,1); val_a = zeros(nEnt,1);
    idx = 0; b = zeros(N,1);

    for e = 1:Ne
        nodes = nec(e,:);
        xe = x_node(nodes);  ye = y_node(nodes);
        Ke = zeros(4);

        for ig = 1:2
            for jg = 1:2
                xi  = gp_q1(ig);  eta = gp_q1(jg);
                wq  = gw_q1(ig)*gw_q1(jg);

                dN_dxi  = 0.25*[-(1-eta), (1-eta), (1+eta), -(1+eta)];
                dN_deta = 0.25*[-(1-xi), -(1+xi), (1+xi), (1-xi)];

                J11 = dN_dxi*xe;  J12 = dN_dxi*ye;
                J21 = dN_deta*xe; J22 = dN_deta*ye;
                detJ = J11*J22 - J12*J21;

                dN_dx = ( J22*dN_dxi - J12*dN_deta)/detJ;
                dN_dy = (-J21*dN_dxi + J11*dN_deta)/detJ;

                Ke = Ke + (dN_dx'*dN_dx + dN_dy'*dN_dy)*detJ*wq;
            end
        end

        for a = 1:4
            for c = 1:4
                idx = idx+1; row_a(idx)=nodes(a); col_a(idx)=nodes(c); val_a(idx)=Ke(a,c);
            end
        end
    end

    dirichlet = false(N,1);
    for i = 1:Nth
        k = (i-1)*Nr + 1;   dirichlet(k) = true; b(k) = 0;
        k = (i-1)*Nr + Nr;  dirichlet(k) = true; b(k) = 1.5*sin(th(i));
    end

    keep = ~dirichlet(row_a(1:idx));
    rf = row_a(keep); cf = col_a(keep); vf = val_a(keep);
    di = find(dirichlet);
    rf = [rf; di]; cf = [cf; di]; vf = [vf; ones(length(di),1)];

    A = sparse(rf, cf, vf, N, N);
    u = A \ b;
    u = reshape(u, Nr, Nth)';

    u_exact = zeros(Nth,Nr);
    for i = 1:Nth
        for j = 1:Nr
            u_exact(i,j) = (r(j) - 1/r(j))*sin(th(i));
        end
    end

    errors_fem_q1(m) = norm(u(:) - u_exact(:)) / sqrt(N);
    dr_fem_q1(m)  = dr;
    dth_fem_q1(m) = dth;
end

p = polyfit(log(dr_fem_q1),  log(errors_fem_q1), 1); slope_r_fem_q1  = p(1);
p = polyfit(log(dth_fem_q1), log(errors_fem_q1), 1); slope_th_fem_q1 = p(1);

% =========================================================================
% Part 5: FEM P1 unstructured (Galerkin, 2nd order Gauss quadrature on triangle)
% Uses the SAME triangle meshes generated for FVM P1 - fair head-to-head with FVM P1
% =========================================================================

errors_fem_p1 = zeros(nHT,1);                                               % L2 error for each P1 FEM mesh

gw_tri = [1/6, 1/6, 1/6];                                                   % 2nd order Gauss quadrature on triangle: edge midpoints

for m = 1:nHT
    md = mesh_data_tri{m};                                                  % Reuse the gmsh triangle mesh from FVM P1
    x_node = md.x;  y_node = md.y;  tri = md.tri;
    N  = length(x_node);
    Ne = size(tri,1);

    nEnt = Ne*9;
    row_a = zeros(nEnt,1); col_a = zeros(nEnt,1); val_a = zeros(nEnt,1);
    idx = 0; b = zeros(N,1);

    dN_dxi_ref  = [-1, 1, 0];                                              % dN_a/dxi for P1 (constant)
    dN_deta_ref = [-1, 0, 1];                                              % dN_a/deta for P1 (constant)

    for e = 1:Ne
        nodes = tri(e,:);
        xe = x_node(nodes);  ye = y_node(nodes);
        Ke = zeros(3);

        J11 = xe(2)-xe(1);  J12 = ye(2)-ye(1);                            % Jacobian (constant on triangle)
        J21 = xe(3)-xe(1);  J22 = ye(3)-ye(1);
        detJ = J11*J22 - J12*J21;                                         % 2*A_T

        dN_dx = ( J22*dN_dxi_ref - J12*dN_deta_ref)/detJ;                 % Constant physical-x derivatives
        dN_dy = (-J21*dN_dxi_ref + J11*dN_deta_ref)/detJ;                 % Constant physical-y derivatives

        for q = 1:3                                                       % Loop over 3 Gauss points (2nd order)
            Ke = Ke + (dN_dx'*dN_dx + dN_dy'*dN_dy)*abs(detJ)*gw_tri(q);
        end

        for a = 1:3
            for c = 1:3
                idx = idx+1; row_a(idx)=nodes(a); col_a(idx)=nodes(c); val_a(idx)=Ke(a,c);
            end
        end
    end

    r_node  = sqrt(x_node.^2 + y_node.^2);
    th_node = atan2(y_node, x_node);
    tol = 1e-6;
    on_inner = abs(r_node - 1) < tol;
    on_outer = abs(r_node - 2) < tol;

    dirichlet = false(N,1);
    for k = 1:N
        if on_inner(k)
            dirichlet(k) = true; b(k) = 0;
        elseif on_outer(k)
            dirichlet(k) = true; b(k) = 1.5*sin(th_node(k));
        end
    end

    keep = ~dirichlet(row_a(1:idx));
    rf = row_a(keep); cf = col_a(keep); vf = val_a(keep);
    di = find(dirichlet);
    rf = [rf; di]; cf = [cf; di]; vf = [vf; ones(length(di),1)];

    A = sparse(rf, cf, vf, N, N);
    u = A \ b;

    u_exact = (r_node - 1./r_node) .* sin(th_node);

    errors_fem_p1(m) = norm(u - u_exact) / sqrt(N);
end

p = polyfit(log(h_tri), log(errors_fem_p1), 1); slope_h_fem_p1 = p(1);     % Convergence order w.r.t. h_mean

% =========================================================================
% Convergence tables
% =========================================================================

fprintf('=== Table 1: Q1 quadrilateral FVM (vertex-centered median-dual, structured) ===\n');
fprintf('%-15s %-12s %-12s %-12s %-10s %-10s\n','Mesh','dr','dtheta','Error','Rate_r','Rate_th');
for m = 1:nMS
    ms = sprintf('%d x %d', Mesh_struct_Nth(m), Mesh_struct_Nr(m));
    if m == 1
        rr = '---'; rt = '---';
    else
        rr = sprintf('%.2f', log(errors_fvm_q1(m-1)/errors_fvm_q1(m))/log(dr_fvm_q1(m-1)/dr_fvm_q1(m)));
        rt = sprintf('%.2f', log(errors_fvm_q1(m-1)/errors_fvm_q1(m))/log(dth_fvm_q1(m-1)/dth_fvm_q1(m)));
    end
    fprintf('%-15s %-12.6f %-12.6f %-12.4e %-10s %-10s\n', ms, dr_fvm_q1(m), dth_fvm_q1(m), errors_fvm_q1(m), rr, rt);
end
fprintf('  Overall convergence order (dr)     : %.2f\n', slope_r_fvm_q1);
fprintf('  Overall convergence order (dtheta) : %.2f\n', slope_th_fvm_q1);

fprintf('\n=== Table 2: P1 triangular FVM (vertex-centered median-dual, unstructured Gmsh) ===\n');
fprintf('%-10s %-12s %-12s %-12s %-10s\n','Nodes','Triangles','h_mean','Error','Rate_h');
for m = 1:nHT
    if m == 1, rh = '---';
    else, rh = sprintf('%.2f', log(errors_fvm_p1(m-1)/errors_fvm_p1(m))/log(h_tri(m-1)/h_tri(m))); end
    fprintf('%-10d %-12d %-12.6f %-12.4e %-10s\n', N_nodes_tri(m), N_elem_tri(m), h_tri(m), errors_fvm_p1(m), rh);
end
fprintf('  Overall convergence order (h) : %.2f\n', slope_h_fvm_p1);

fprintf('\n=== Table 3: P1 triangular FEM (Galerkin, unstructured Gmsh, 2nd order Gauss quadrature) ===\n');
fprintf('%-10s %-12s %-12s %-12s %-10s\n','Nodes','Triangles','h_mean','Error','Rate_h');
for m = 1:nHT
    if m == 1, rh = '---';
    else, rh = sprintf('%.2f', log(errors_fem_p1(m-1)/errors_fem_p1(m))/log(h_tri(m-1)/h_tri(m))); end
    fprintf('%-10d %-12d %-12.6f %-12.4e %-10s\n', N_nodes_tri(m), N_elem_tri(m), h_tri(m), errors_fem_p1(m), rh);
end
fprintf('  Overall convergence order (h) : %.2f\n', slope_h_fem_p1);

fprintf('\n=== Table 3b: Unstructured FVM P1 vs FEM P1 (head-to-head on identical Gmsh triangle meshes) ===\n');
fprintf('%-10s %-12s %-16s %-16s %-14s\n','Nodes','h_mean','FVM P1 error','FEM P1 error','|diff|');
for m = 1:nHT
    fprintf('%-10d %-12.6f %-16.4e %-16.4e %-14.4e\n', N_nodes_tri(m), h_tri(m), errors_fvm_p1(m), errors_fem_p1(m), abs(errors_fvm_p1(m)-errors_fem_p1(m)));
end
fprintf('  FVM P1 slope (h) : %.2f    FEM P1 slope (h) : %.2f\n', slope_h_fvm_p1, slope_h_fem_p1);

fprintf('\n=== Table 4: Finite Difference Method (5-point central, polar coords) ===\n');
fprintf('%-15s %-12s %-12s %-12s %-10s %-10s\n','Mesh','dr','dtheta','Error','Rate_r','Rate_th');
for m = 1:nMS
    ms = sprintf('%d x %d', Mesh_struct_Nth(m), Mesh_struct_Nr(m));
    if m == 1
        rr = '---'; rt = '---';
    else
        rr = sprintf('%.2f', log(errors_fdm(m-1)/errors_fdm(m))/log(dr_fdm(m-1)/dr_fdm(m)));
        rt = sprintf('%.2f', log(errors_fdm(m-1)/errors_fdm(m))/log(dth_fdm(m-1)/dth_fdm(m)));
    end
    fprintf('%-15s %-12.6f %-12.6f %-12.4e %-10s %-10s\n', ms, dr_fdm(m), dth_fdm(m), errors_fdm(m), rr, rt);
end
fprintf('  Overall convergence order (dr)     : %.2f\n', slope_r_fdm);
fprintf('  Overall convergence order (dtheta) : %.2f\n', slope_th_fdm);

fprintf('\n=== Table 5: Finite Element Method (Q1, structured, 2x2 Gauss) ===\n');
fprintf('%-15s %-12s %-12s %-12s %-10s %-10s\n','Mesh','dr','dtheta','Error','Rate_r','Rate_th');
for m = 1:nMS
    ms = sprintf('%d x %d', Mesh_struct_Nth(m), Mesh_struct_Nr(m));
    if m == 1
        rr = '---'; rt = '---';
    else
        rr = sprintf('%.2f', log(errors_fem_q1(m-1)/errors_fem_q1(m))/log(dr_fem_q1(m-1)/dr_fem_q1(m)));
        rt = sprintf('%.2f', log(errors_fem_q1(m-1)/errors_fem_q1(m))/log(dth_fem_q1(m-1)/dth_fem_q1(m)));
    end
    fprintf('%-15s %-12.6f %-12.6f %-12.4e %-10s %-10s\n', ms, dr_fem_q1(m), dth_fem_q1(m), errors_fem_q1(m), rr, rt);
end
fprintf('  Overall convergence order (dr)     : %.2f\n', slope_r_fem_q1);
fprintf('  Overall convergence order (dtheta) : %.2f\n', slope_th_fem_q1);

fprintf('\n=== Table 6: Combined comparison (all five methods) ===\n');
fprintf('%-10s %-14s %-14s %-16s %-14s %-14s\n','Mesh idx','FVM Q1','FVM P1','FEM P1 unstr','FDM','FEM Q1');
for m = 1:nMS
    ms = sprintf('%dx%d', Mesh_struct_Nth(m), Mesh_struct_Nr(m));
    fprintf('%-10s %-14.4e %-14.4e %-16.4e %-14.4e %-14.4e\n', ms, errors_fvm_q1(m), errors_fvm_p1(m), errors_fem_p1(m), errors_fdm(m), errors_fem_q1(m));
end
fprintf('%-10s %-14.2f %-14.2f %-16.2f %-14.2f %-14.2f\n','Slope', slope_r_fvm_q1, slope_h_fvm_p1, slope_h_fem_p1, slope_r_fdm, slope_r_fem_q1);

% =========================================================================
% Convergence plots (9 plots)  -- saved at 4K (300 dpi via exportgraphics)
% =========================================================================

% ----- Plot 1: FVM Q1 (structured) vs Delta_R -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(dr_fvm_q1, errors_fvm_q1, 'bo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
c_ref = errors_fvm_q1(1)/dr_fvm_q1(1)^2;
loglog(dr_fvm_q1, c_ref*dr_fvm_q1.^2, 'k--', 'LineWidth',1);
for m = 1:nMS
    text(dr_fvm_q1(m)*1.04, errors_fvm_q1(m)*0.82, sprintf('%dx%d',Mesh_struct_Nth(m),Mesh_struct_Nr(m)),'FontSize',9,'FontWeight','bold');
end
xlabel('\Delta r'); ylabel('Error');
title(sprintf('FVM Q1 (median-dual) - Convergence vs \\Delta r  (slope = %.2f)', slope_r_fvm_q1));
legend('FVM Q1 (median-dual)','O(\Delta r^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_01_fvm_q1_convergence_dr.png'));

% ----- Plot 2: FVM Q1 (structured) vs Delta_Theta -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(dth_fvm_q1, errors_fvm_q1, 'bo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
c_ref = errors_fvm_q1(1)/dth_fvm_q1(1)^2;
loglog(dth_fvm_q1, c_ref*dth_fvm_q1.^2, 'k--', 'LineWidth',1);
for m = 1:nMS
    text(dth_fvm_q1(m)*1.04, errors_fvm_q1(m)*0.82, sprintf('%dx%d',Mesh_struct_Nth(m),Mesh_struct_Nr(m)),'FontSize',9,'FontWeight','bold');
end
xlabel('\Delta\theta'); ylabel('Error');
title(sprintf('FVM Q1 (median-dual) - Convergence vs \\Delta\\theta  (slope = %.2f)', slope_th_fvm_q1));
legend('FVM Q1 (median-dual)','O(\Delta\theta^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_02_fvm_q1_convergence_dtheta.png'));

% ----- Plot 3: Structured methods (FVM Q1, FDM, FEM Q1) vs Delta_R -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(dr_fvm_q1, errors_fvm_q1, 'bo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
loglog(dr_fdm,    errors_fdm,    'rs-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(dr_fem_q1, errors_fem_q1, 'g^-', 'LineWidth',1.5, 'MarkerSize',8);
c_ref = errors_fvm_q1(1)/dr_fvm_q1(1)^2;
loglog(dr_fvm_q1, c_ref*dr_fvm_q1.^2, 'k--', 'LineWidth',1);
xlabel('\Delta r'); ylabel('Error');
title('Structured Methods Convergence vs \Delta r (FVM Q1 vs FDM vs FEM Q1)');
legend(sprintf('FVM Q1 (slope = %.2f)',slope_r_fvm_q1), sprintf('FDM (slope = %.2f)',slope_r_fdm), ...
       sprintf('FEM Q1 (slope = %.2f)',slope_r_fem_q1), 'O(\Delta r^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_03_structured_convergence_dr.png'));

% ----- Plot 4: Structured methods (FVM Q1, FDM, FEM Q1) vs Delta_Theta -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(dth_fvm_q1, errors_fvm_q1, 'bo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
loglog(dth_fdm,    errors_fdm,    'rs-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(dth_fem_q1, errors_fem_q1, 'g^-', 'LineWidth',1.5, 'MarkerSize',8);
c_ref = errors_fvm_q1(1)/dth_fvm_q1(1)^2;
loglog(dth_fvm_q1, c_ref*dth_fvm_q1.^2, 'k--', 'LineWidth',1);
xlabel('\Delta\theta'); ylabel('Error');
title('Structured Methods Convergence vs \Delta\theta (FVM Q1 vs FDM vs FEM Q1)');
legend(sprintf('FVM Q1 (slope = %.2f)',slope_th_fvm_q1), sprintf('FDM (slope = %.2f)',slope_th_fdm), ...
       sprintf('FEM Q1 (slope = %.2f)',slope_th_fem_q1), 'O(\Delta\theta^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_04_structured_convergence_dtheta.png'));

% ----- Plot 5: FEM P1 triangular (unstructured) vs h_mean -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(h_tri, errors_fem_p1, 'cs-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
c_ref = errors_fem_p1(1)/h_tri(1)^2;
loglog(h_tri, c_ref*h_tri.^2, 'k--', 'LineWidth',1);
for m = 1:nHT
    text(h_tri(m)*1.04, errors_fem_p1(m)*0.82, sprintf('h=%g',target_h_tri(m)),'FontSize',9,'FontWeight','bold');
end
xlabel('h_{mean}'); ylabel('Error');
title(sprintf('FEM P1 (triangular, unstructured) - Convergence vs h_{mean} (slope = %.2f)', slope_h_fem_p1));
legend('FEM P1 (Galerkin, 2nd order Gauss)','O(h^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_05_fem_p1_convergence_h.png'));

% ----- Plot 6: FVM P1 triangular (unstructured) vs h_mean -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(h_tri, errors_fvm_p1, 'mo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
c_ref = errors_fvm_p1(1)/h_tri(1)^2;
loglog(h_tri, c_ref*h_tri.^2, 'k--', 'LineWidth',1);
for m = 1:nHT
    text(h_tri(m)*1.04, errors_fvm_p1(m)*0.82, sprintf('h=%g',target_h_tri(m)),'FontSize',9,'FontWeight','bold');
end
xlabel('h_{mean}'); ylabel('Error');
title(sprintf('FVM P1 (triangular, unstructured) - Convergence vs h_{mean} (slope = %.2f)', slope_h_fvm_p1));
legend('FVM P1 (median-dual)','O(h^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_06_fvm_p1_convergence_h.png'));

% ----- Plot 7: Triangular unstructured comparison FEM P1 vs FVM P1 vs h_mean -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(h_tri, errors_fvm_p1, 'mo-',  'LineWidth',1.5, 'MarkerSize',9); hold on;
loglog(h_tri, errors_fem_p1, 'cs--', 'LineWidth',1.5, 'MarkerSize',6);
c_ref = errors_fvm_p1(1)/h_tri(1)^2;
loglog(h_tri, c_ref*h_tri.^2, 'k--', 'LineWidth',1);
for m = 1:nHT
    text(h_tri(m)*1.04, errors_fvm_p1(m)*0.82, sprintf('h=%g',target_h_tri(m)),'FontSize',9,'FontWeight','bold');
end
xlabel('h_{mean}'); ylabel('Error');
title('Triangular Unstructured Comparison: FEM P1 vs FVM P1');
legend(sprintf('FVM P1 (median-dual) slope = %.2f',slope_h_fvm_p1), ...
       sprintf('FEM P1 (Galerkin, 2nd order Gauss) slope = %.2f',slope_h_fem_p1), 'O(h^2)','Location','best'); grid on;
save_fig(fig, fullfile(outdir,'p3v2_07_triangular_unstructured_convergence_h.png'));

% ----- Plot 8: ALL METHODS COMPARISON vs Delta_R (structured) and h_mean (unstructured) -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(dr_fvm_q1, errors_fvm_q1, 'bo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
loglog(dr_fdm,    errors_fdm,    'rs-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(dr_fem_q1, errors_fem_q1, 'g^-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(h_tri,     errors_fvm_p1, 'mD-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(h_tri,     errors_fem_p1, 'cs-', 'LineWidth',1.5, 'MarkerSize',8);
all_h = sort([dr_fvm_q1; h_tri]);
c_ref = errors_fvm_q1(1)/dr_fvm_q1(1)^2;
loglog(all_h, c_ref*all_h.^2, 'k--', 'LineWidth',1);
xlabel('Mesh size  h  (\Delta r for structured, h_{mean} for unstructured)'); ylabel('Error');
title('All Methods Comparison vs \Delta r & h_{mean}');
legend(sprintf('FVM Q1 structured  (slope = %.2f)',slope_r_fvm_q1), ...
       sprintf('FDM structured       (slope = %.2f)',slope_r_fdm), ...
       sprintf('FEM Q1 structured    (slope = %.2f)',slope_r_fem_q1), ...
       sprintf('FVM P1 unstructured  (slope = %.2f)',slope_h_fvm_p1), ...
       sprintf('FEM P1 unstructured  (slope = %.2f)',slope_h_fem_p1), 'O(h^2)','Location','best','FontSize',8); grid on;
save_fig(fig, fullfile(outdir,'p3v2_08_all_methods_convergence_dr_h.png'));

% ----- Plot 9: ALL METHODS COMPARISON vs Delta_Theta (structured) and h_mean (unstructured) -----
fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 7.2]);
loglog(dth_fvm_q1, errors_fvm_q1, 'bo-', 'LineWidth',1.5, 'MarkerSize',8); hold on;
loglog(dth_fdm,    errors_fdm,    'rs-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(dth_fem_q1, errors_fem_q1, 'g^-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(h_tri,      errors_fvm_p1, 'mD-', 'LineWidth',1.5, 'MarkerSize',8);
loglog(h_tri,      errors_fem_p1, 'cs-', 'LineWidth',1.5, 'MarkerSize',8);
all_h = sort([dth_fvm_q1; h_tri]);
c_ref = errors_fvm_q1(1)/dth_fvm_q1(1)^2;
loglog(all_h, c_ref*all_h.^2, 'k--', 'LineWidth',1);
xlabel('Mesh size  h  (\Delta\theta for structured, h_{mean} for unstructured)'); ylabel('Error');
title('All Methods Comparison vs \Delta\theta & h_{mean}');
legend(sprintf('FVM Q1 structured  (slope = %.2f)',slope_th_fvm_q1), ...
       sprintf('FDM structured       (slope = %.2f)',slope_th_fdm), ...
       sprintf('FEM Q1 structured    (slope = %.2f)',slope_th_fem_q1), ...
       sprintf('FVM P1 unstructured  (slope = %.2f)',slope_h_fvm_p1), ...
       sprintf('FEM P1 unstructured  (slope = %.2f)',slope_h_fem_p1), 'O(h^2)','Location','best','FontSize',8); grid on;
save_fig(fig, fullfile(outdir,'p3v2_09_all_methods_convergence_dtheta_h.png'));

% =========================================================================
% Mesh visualizations  (patch = MATLAB equivalent of Python LineCollection)
% =========================================================================

% --- 3-panel FVM Q1 structured meshes ---
fig = figure('Visible','off','Units','inches','Position',[0 0 19.2 6.4]);
for idx = 1:nMS
    Nth = Mesh_struct_Nth(idx); Nr = Mesh_struct_Nr(idx);
    [xn, yn, nc] = build_q1_mesh(Nth, Nr);
    subplot(1,3,idx);
    if Nth <= 81, lw = 0.6; elseif Nth <= 161, lw = 0.3; else, lw = 0.15; end
    patch('Faces', nc, 'Vertices', [xn yn], 'FaceColor','none', 'EdgeColor','b', 'LineWidth', lw); hold on;
    if Nth <= 81, plot(xn, yn, 'k.', 'MarkerSize', 3); end
    axis equal; title(sprintf('FVM Q1 mesh: %dx%d  (%d elements)', Nth, Nr, Nth*(Nr-1)));
    xlabel('x'); ylabel('y');
end
save_fig(fig, fullfile(outdir,'p3v2_mesh_fvm_q1_meshes.png'));

% --- 3-panel FVM P1 unstructured meshes ---
fig = figure('Visible','off','Units','inches','Position',[0 0 19.2 6.4]);
for idx = 1:nHT
    md = mesh_data_tri{idx};
    subplot(1,3,idx);
    if idx == 1, lw = 0.8; elseif idx == 2, lw = 0.4; else, lw = 0.2; end
    patch('Faces', md.tri, 'Vertices', [md.x md.y], 'FaceColor','none', 'EdgeColor','m', 'LineWidth', lw);
    axis equal; title(sprintf('FVM P1 mesh: h=%g (%d tris, %d nodes)', target_h_tri(idx), N_elem_tri(idx), N_nodes_tri(idx)));
    xlabel('x'); ylabel('y');
end
save_fig(fig, fullfile(outdir,'p3v2_mesh_fvm_p1_meshes.png'));

% --- 3-panel FEM P1 unstructured meshes (same triangle meshes, cyan) ---
fig = figure('Visible','off','Units','inches','Position',[0 0 19.2 6.4]);
for idx = 1:nHT
    md = mesh_data_tri{idx};
    subplot(1,3,idx);
    if idx == 1, lw = 0.8; elseif idx == 2, lw = 0.4; else, lw = 0.2; end
    patch('Faces', md.tri, 'Vertices', [md.x md.y], 'FaceColor','none', 'EdgeColor','c', 'LineWidth', lw);
    axis equal; title(sprintf('FEM P1 mesh: h=%g (%d tris, %d nodes)', target_h_tri(idx), N_elem_tri(idx), N_nodes_tri(idx)));
    xlabel('x'); ylabel('y');
end
save_fig(fig, fullfile(outdir,'p3v2_mesh_fem_p1_meshes.png'));

% --- Individual 4K FVM Q1 mesh plots ---
for idx = 1:nMS
    Nth = Mesh_struct_Nth(idx); Nr = Mesh_struct_Nr(idx);
    [xn, yn, nc] = build_q1_mesh(Nth, Nr);
    fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 12.8]);
    if Nth <= 81, lw = 0.6; elseif Nth <= 161, lw = 0.3; else, lw = 0.15; end
    patch('Faces', nc, 'Vertices', [xn yn], 'FaceColor','none', 'EdgeColor','b', 'LineWidth', lw); hold on;
    if Nth <= 81, plot(xn, yn, 'k.', 'MarkerSize', 3); end
    axis equal; title(sprintf('FVM Q1 mesh: %dx%d  (%d elements)', Nth, Nr, Nth*(Nr-1)),'FontSize',16);
    xlabel('x'); ylabel('y');
    save_fig(fig, fullfile(outdir, sprintf('p3v2_mesh_fvm_q1_%dx%d.png', Nth, Nr)));
end

% --- Individual 4K FVM P1 mesh plots ---
for idx = 1:nHT
    md = mesh_data_tri{idx};
    lw_set = [0.8, 0.4, 0.2]; lw = lw_set(idx);
    fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 12.8]);
    patch('Faces', md.tri, 'Vertices', [md.x md.y], 'FaceColor','none', 'EdgeColor','m', 'LineWidth', lw);
    axis equal; title(sprintf('FVM P1 mesh: h=%g (%d tris, %d nodes)', target_h_tri(idx), N_elem_tri(idx), N_nodes_tri(idx)),'FontSize',16);
    xlabel('x'); ylabel('y');
    save_fig(fig, fullfile(outdir, sprintf('p3v2_mesh_fvm_p1_h%g.png', target_h_tri(idx))));
end

% --- Individual 4K FEM P1 mesh plots (same triangle meshes, cyan) ---
for idx = 1:nHT
    md = mesh_data_tri{idx};
    lw_set = [0.8, 0.4, 0.2]; lw = lw_set(idx);
    fig = figure('Visible','off','Units','inches','Position',[0 0 12.8 12.8]);
    patch('Faces', md.tri, 'Vertices', [md.x md.y], 'FaceColor','none', 'EdgeColor','c', 'LineWidth', lw);
    axis equal; title(sprintf('FEM P1 mesh: h=%g (%d tris, %d nodes)', target_h_tri(idx), N_elem_tri(idx), N_nodes_tri(idx)),'FontSize',16);
    xlabel('x'); ylabel('y');
    save_fig(fig, fullfile(outdir, sprintf('p3v2_mesh_fem_p1_h%g.png', target_h_tri(idx))));
end

fprintf('\nAll done. %d figures saved to %s/\n', 9 + 3 + nMS + 2*nHT, outdir);

% =========================================================================
% LOCAL FUNCTIONS
% =========================================================================

function exe = find_gmsh_exe()
    % Locate a runnable standalone gmsh.exe (self-contained). Hard-code user_path to force one.
    user_path = '';                                                        % <-- optionally set full path to gmsh.exe here
    cands = {};
    if ~isempty(user_path), cands{end+1} = user_path; end
    cands{end+1} = fullfile(pwd,'gmsh-4.15.2-Windows64 (1)','gmsh-4.15.2-Windows64','gmsh.exe');
    cands{end+1} = fullfile(pwd,'gmsh-4.15.2-Windows64','gmsh-4.15.2-Windows64','gmsh.exe');
    cands{end+1} = fullfile(pwd,'gmsh-4.15.2-Windows64','gmsh.exe');
    cands{end+1} = 'gmsh';                                                  % on the system PATH
    exe = '';
    for i = 1:numel(cands)
        [st, ~] = system(['"' cands{i} '" --version']);                    % --version succeeds only if the exe + its DLLs load
        if st == 0, exe = cands{i}; return; end
    end
    error(['Could not find a runnable gmsh.exe. Download the STANDALONE app ', ...
           '(gmsh-x.x.x-Windows64.zip, NOT the -sdk) from https://gmsh.info, unzip it into ', ...
           'this project folder, or set user_path inside find_gmsh_exe().']);
end

function [x_node, y_node, tri] = gmsh_annulus_mesh(gmsh_exe, h, m)
    % Generate a P1 triangle mesh of the annulus r=[1,2] by driving gmsh.exe, then parse the .msh.
    geo = fullfile(tempdir, sprintf('annulus_p3_%d.geo', m));
    msh = fullfile(tempdir, sprintf('annulus_p3_%d.msh', m));
    fid = fopen(geo, 'w');
    fprintf(fid, 'SetFactory("OpenCASCADE");\n');
    fprintf(fid, 'Disk(1) = {0, 0, 0, 2.0};\n');                           % Outer disk of radius 2
    fprintf(fid, 'Disk(2) = {0, 0, 0, 1.0};\n');                           % Inner disk of radius 1
    fprintf(fid, 'BooleanDifference(3) = { Surface{1}; Delete; }{ Surface{2}; Delete; };\n');  % Annulus
    fprintf(fid, 'Mesh.MeshSizeMin = %.10g;\n', h);                        % Target minimum element size
    fprintf(fid, 'Mesh.MeshSizeMax = %.10g;\n', h);                        % Target maximum element size
    fprintf(fid, 'Mesh.Algorithm = 6;\n');                                 % Frontal-Delaunay (matches the Python run)
    fclose(fid);
    cmd = sprintf('"%s" "%s" -2 -format msh2 -o "%s" -v 0', gmsh_exe, geo, msh);
    [st, out] = system(cmd);                                               % Generate the 2D mesh
    if st ~= 0 || ~isfile(msh)
        error('gmsh meshing failed (h=%g):\n%s', h, out);
    end
    [x_node, y_node, tri] = read_msh2(msh);                                % Parse nodes + triangle connectivity
end

function [x_node, y_node, tri] = read_msh2(fname)
    % Parse a Gmsh ASCII msh2 file: node coords and 3-node triangle connectivity (1-based).
    fid = fopen(fname, 'r'); x_node = []; y_node = []; tri = [];
    while true
        line = fgetl(fid);
        if ~ischar(line), break; end
        s = strtrim(line);
        if strcmp(s, '$Nodes')
            nn = str2double(fgetl(fid));                                   % Node count
            C = textscan(fid, '%f %f %f %f', nn);                          % tag x y z
            tags = C{1}; Nmax = round(max(tags));
            x_node = zeros(Nmax,1); y_node = zeros(Nmax,1);
            x_node(tags) = C{2}; y_node(tags) = C{3};                      % Index by tag (1-based, contiguous)
        elseif strcmp(s, '$Elements')
            ne = str2double(fgetl(fid));                                   % Element count (incl. points/lines/triangles)
            tri = zeros(ne,3); k = 0;
            for i = 1:ne
                row = sscanf(fgetl(fid), '%d')';
                if numel(row) >= 3 && row(2) == 2                          % type 2 = 3-node triangle
                    k = k + 1; tri(k,:) = row(end-2:end);                  % last 3 columns = node ids
                end
            end
            tri = tri(1:k,:);
        end
    end
    fclose(fid);
end

function [x_node, y_node, nec] = build_q1_mesh(Nth, Nr)
    % Build structured annulus nodes and Q1 connectivity (periodic wrap in theta)
    th = linspace(0, 2*pi, Nth+1); th(end) = [];
    r  = linspace(1, 2, Nr);
    N  = Nth*Nr;
    x_node = zeros(N,1); y_node = zeros(N,1);
    for i = 1:Nth
        for j = 1:Nr
            k = (i-1)*Nr + j;
            x_node(k) = r(j)*cos(th(i));
            y_node(k) = r(j)*sin(th(i));
        end
    end
    Ne = Nth*(Nr-1);
    nec = zeros(Ne,4); e = 0;
    for i = 1:Nth
        i_next = mod(i, Nth) + 1;
        for j = 1:Nr-1
            e = e + 1;
            nec(e,:) = [(i-1)*Nr+j, (i_next-1)*Nr+j, (i_next-1)*Nr+(j+1), (i-1)*Nr+(j+1)];
        end
    end
end

function save_fig(fig, fname)
    % Save figure at true 4K. print renders the full figure at (figure-inch-size x 300 dpi):
    % 12.8x7.2 in -> 3840x2160, 12.8x12.8 -> 3840x3840, 19.2x6.4 -> 5760x1920.
    set(fig, 'PaperPositionMode', 'auto');
    print(fig, fname, '-dpng', '-r300');
    close(fig);
end
