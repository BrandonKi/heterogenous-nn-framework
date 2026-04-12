#include <ml/nn.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

static double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

int main() {
  try {
    const std::vector<double> x_data = {
        0.1257302210933933,  -0.1321048632913019, 0.6404226504432821,  0.10490011715303971,
        -0.535669373161111,  0.36159505490948474, 1.3040000451301372,  0.9470809631292422,
        -0.7037352358069926, -1.2654214710460525, -0.6232744625373522, 0.0413259793472436,
    };
    const std::vector<double> w_data = {-2.3250307746388343, -0.21879166393254573, -1.2459109472530652,
                                          -0.7322673547034516, -0.5442589828573099, -0.31630015636915454};
    const std::vector<double> gw_ref = {-1.1605213538930128, -1.1605213538930128, -1.1589438356984632,
                                        -1.1589438356984632, 0.4029210342567283,  0.4029210342567283};
    const std::vector<double> gx_ref = {
        0.0, 0.0, 0.0,        -2.54382243857138, -1.978178301956517, -0.8605591392264644,
        0.0, 0.0, 0.0,        -2.54382243857138, -1.978178301956517, -0.8605591392264644,
    };

    auto x = ml::make_variable({4, 3}, x_data, true);
    auto w = ml::make_variable({3, 2}, w_data, true);
    auto h = ml::Variable::matmul(x, w);
    auto h_relu = ml::Variable::relu(h);
    auto loss = ml::Variable::sum_all(h_relu);
    loss->backward();

    std::vector<double> gx(x->grad.data_ref().begin(), x->grad.data_ref().end());
    std::vector<double> gw(w->grad.data_ref().begin(), w->grad.data_ref().end());

    const double tol = 1e-9;
    if (max_abs_diff(gw, gw_ref) >= tol || max_abs_diff(gx, gx_ref) >= tol) {
      std::cerr << "gradient mismatch\n";
      return 1;
    }
    std::cout << "autograd matches reference\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
