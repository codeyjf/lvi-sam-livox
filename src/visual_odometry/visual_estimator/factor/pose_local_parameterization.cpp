#include "pose_local_parameterization.h"

bool PoseLocalParameterization::Plus(const double *x, const double *delta, double *x_plus_delta) const
{
    Eigen::Map<const Eigen::Vector3d> _p(x);
    Eigen::Map<const Eigen::Quaterniond> _q(x + 3);

    Eigen::Map<const Eigen::Vector3d> dp(delta);

    Eigen::Quaterniond dq = Utility::deltaQ(Eigen::Map<const Eigen::Vector3d>(delta + 3));

    Eigen::Map<Eigen::Vector3d> p(x_plus_delta);
    Eigen::Map<Eigen::Quaterniond> q(x_plus_delta + 3);

    p = _p + dp;
    q = (_q * dq).normalized();

    return true;
}
bool PoseLocalParameterization::PlusJacobian(const double *x, double *jacobian) const
{
    Eigen::Map<Eigen::Matrix<double, 7, 6, Eigen::RowMajor>> j(jacobian);
    j.topRows<6>().setIdentity();
    j.bottomRows<1>().setZero();

    return true;
}
bool PoseLocalParameterization::RightMultiplyByPlusJacobian(const double *x, const int num_rows,
                                                             const double *ambient_matrix,
                                                             double *tangent_matrix) const
{
    // PlusJacobian J is (7, 6): top 6x6 = I, bottom row = 0
    // T = A * J = first 6 columns of A
    const int ambient_size = AmbientSize();   // 7
    const int tangent_size = TangentSize();   // 6

    for (int r = 0; r < num_rows; ++r)
    {
        for (int c = 0; c < tangent_size; ++c)
        {
            tangent_matrix[r * tangent_size + c] = ambient_matrix[r * ambient_size + c];
        }
    }
    return true;
}
bool PoseLocalParameterization::Minus(const double *y, const double *x,
                                       double *y_minus_x) const
{
    // Position difference
    y_minus_x[0] = y[0] - x[0];
    y_minus_x[1] = y[1] - x[1];
    y_minus_x[2] = y[2] - x[2];

    // Rotation difference: delta_q = x_q^{-1} * y_q
    Eigen::Map<const Eigen::Quaterniond> q_x(x + 3);
    Eigen::Map<const Eigen::Quaterniond> q_y(y + 3);
    Eigen::Quaterniond dq = q_x.conjugate() * q_y;

    // Convert quaternion to rotation vector (tangent space)
    Eigen::Vector3d v(dq.x(), dq.y(), dq.z());
    double          v_norm = v.norm();
    if (v_norm < 1e-10)
    {
        y_minus_x[3] = 0.0;
        y_minus_x[4] = 0.0;
        y_minus_x[5] = 0.0;
    }
    else
    {
        v /= v_norm;
        double theta = 2.0 * std::atan2(v_norm, dq.w());
        if (theta > M_PI)
            theta -= 2.0 * M_PI;
        if (theta < -M_PI)
            theta += 2.0 * M_PI;
        y_minus_x[3] = theta * v(0);
        y_minus_x[4] = theta * v(1);
        y_minus_x[5] = theta * v(2);
    }
    return true;
}
bool PoseLocalParameterization::MinusJacobian(const double *x, double *jacobian) const
{
    // MinusJacobian is 6x7: [I_6, 0] (first 6 columns = identity, last column = 0)
    Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> j(jacobian);
    j.setZero();
    j.block<6, 6>(0, 0).setIdentity();

    return true;
}
