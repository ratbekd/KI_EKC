"""Estimating equations of the revised paper.

Smooth activation model (Section 'From theory to estimation'): with many abatement
activities in group j whose log activation incomes are logistic with centre m_jt and
scale tau, aggregation of ln I_j = ln Ibar_j - theta_j max(0, ln c - ln r_jk) gives

    ln I_j,it = a_ij - theta_j * tau * softplus((ln y_it - m_j,it) / tau),

using c ~ y, which holds to within the abatement share of income. The centre of the
activation distribution falls as abatement becomes cheaper:

    trend:     m_j,t  = mu_j - gamma_j * t
    measured:  m_j,t  = mu_j - kappa_j * (ln K_t - ln K_1990)          (global deployment)
    exposure:  m_j,it = mu_j - (kappa_j + phi_j * x_i) * (ln K_t - ln K_1990)
"""
import numpy as np


def softplus(z):
    return np.logaddexp(0.0, z)


def logistic(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def hinge(lny, m, theta, tau):
    return -theta * tau * softplus((lny - m) / tau)
