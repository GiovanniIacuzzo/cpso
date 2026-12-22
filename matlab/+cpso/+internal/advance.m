function [p_next,p_dot_next] = advance(p_k,p_dot_k,p_ib,p_gb,c_c,c_s,r_1,r_2,mu_k,dt)
%ADVANCE Orlando and Ricciardello, Eqs. (5)-(18). Local time starts at zero.

% Eqs. (5)-(6). Use the random multipliers in the forcing.
f_k = c_c * r_1 .* p_ib + c_s * r_2 .* p_gb;
omega_k_sq = c_c * r_1 + c_s * r_2;
omega_k = sqrt(omega_k_sq);
active = omega_k ~= 0;
zeta_k = zeros(size(omega_k));
zeta_k(active) = (1-mu_k) ./ (2 * omega_k(active));
particular = zeros(size(p_k));
if any(active)
    particular(active,:) = f_k(active,:) ./ omega_k_sq(active);
end

% Eq. (13). A complex square root includes the conjugate pair.
root = sqrt(complex(zeta_k.^2 - 1));
lambda_1_k = -omega_k .* (zeta_k + root);
lambda_2_k = -omega_k .* (zeta_k - root);
% With zero attraction the characteristic equation follows from (5).
lambda_1_k(~active) = -(1-mu_k);
lambda_2_k(~active) = 0;

distinct = lambda_1_k ~= lambda_2_k;
p_next = zeros(size(p_k));
p_dot_next = zeros(size(p_dot_k));
if any(distinct)
    [p_next(distinct,:),p_dot_next(distinct,:)] = distinctRoots( ...
        p_k(distinct,:),p_dot_k(distinct,:),particular(distinct,:), ...
        lambda_1_k(distinct),lambda_2_k(distinct),dt);
end
if any(~distinct)
    [p_next(~distinct,:),p_dot_next(~distinct,:)] = repeatedRoot( ...
        p_k(~distinct,:),p_dot_k(~distinct,:),particular(~distinct,:), ...
        real(lambda_1_k(~distinct)),dt);
end
end

function [p_next,p_dot_next] = distinctRoots(p_k,p_dot_k,particular,lambda_1_k,lambda_2_k,dt)
% Eq. (15) at the local origin, followed by (14) and its derivative.
c_1_k = ((p_k-particular).*lambda_2_k-p_dot_k) ./ (lambda_2_k-lambda_1_k);
c_2_k = (p_dot_k-(p_k-particular).*lambda_1_k) ./ (lambda_2_k-lambda_1_k);
exp_1 = exp(lambda_1_k * dt);
exp_2 = exp(lambda_2_k * dt);
p_next = real(c_1_k.*exp_1 + c_2_k.*exp_2 + particular);
p_dot_next = real(lambda_1_k.*c_1_k.*exp_1 + lambda_2_k.*c_2_k.*exp_2);

% Regroup the two exponentials only to avoid cancellation for close real roots.
near = imag(lambda_1_k)==0 & abs(lambda_2_k-lambda_1_k)*dt < 1e-4;
if any(near)
    gap = real(lambda_1_k(near)-lambda_2_k(near));
    correction = c_1_k(near,:) .* expm1(gap * dt);
    p_next(near,:) = real(particular(near,:) + exp_2(near) .* ...
        (p_k(near,:)-particular(near,:) + correction));
    p_dot_next(near,:) = real(exp_2(near) .* ...
        (p_dot_k(near,:) + lambda_1_k(near).*correction));
end
end

function [p_next,p_dot_next] = repeatedRoot(p_k,p_dot_k,particular,lambda_bar_k,dt)
% Eqs. (17)-(18) at the local origin, followed by (16) and its derivative.
c_1_k = p_k - particular;
c_2_k = p_dot_k - lambda_bar_k .* (p_k-particular);
exp_k = exp(lambda_bar_k * dt);
p_next = (c_1_k + c_2_k*dt) .* exp_k + particular;
p_dot_next = (c_2_k + lambda_bar_k.*(c_1_k+c_2_k*dt)) .* exp_k;
end
