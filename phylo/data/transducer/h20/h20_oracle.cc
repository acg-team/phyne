// Oracle driver for the H20 (Holmes 2020) moments / pair-HMM model.
//
// Compile against the upstream trajectory-likelihood sources
// (https://github.com/ihh/trajectory-likelihood, MIT licence):
//
//   g++ -std=c++11 -O3 -I<upstream> h20_oracle.cc \
//       <upstream>/moments.cpp <upstream>/rk4.cpp <upstream>/mid.cpp \
//       <upstream>/trajec.cpp <upstream>/util.cpp -o h20_oracle
//
// Modes (input is whitespace-separated lines on stdin):
//
//   h20_oracle moments  < input.txt
//     input:  lambda mu x y time dt
//     output: CSV with T(t) (TMM,TMI,TIM,TDI) and derived a..r transitions
//
//   h20_oracle chop < input.txt
//     input:  lambda mu x y time dt max_len
//     output: CSV with the internal chop-zone probability matrix entries
//             prob(n_inserted, n_deleted)
//
// The GGI parameters (lambda, mu, x, y) are mapped to trajectory-likelihood's
// IndelParams long-indel parameterisation exactly as in upstream trajeclike.cpp:
//   mu_LI    = mu / (1 - y)
//   gamma_LI = lambda * (1 - x) / (mu * (1 - y))
//   rDel = y, rIns = x
// so params.totalInsertionRatePerSite() == lambda and
// params.totalRightwardDeletionRatePerSite() == mu.

#include <cmath>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "mid.h"
#include "moments.h"
#include "trajec.h"

using namespace TrajectoryLikelihood;
using namespace std;

static IndelParams make_params(double lambda, double mu, double x, double y) {
  const double mu_li = mu / (1.0 - y);
  const double gamma_li = (lambda * (1.0 - x)) / (mu * (1.0 - y));
  return IndelParams(gamma_li, mu_li, y, x);
}

int main(int argc, char** argv) {
  ios::sync_with_stdio(false);
  cin.tie(nullptr);
  cout << setprecision(17);

  if (argc != 2) {
    cerr << "usage: h20_oracle moments|chop < input.txt\n";
    return 2;
  }
  const string mode = argv[1];

  string line;
  if (mode == "moments") {
    cout << "lambda,mu,x,y,time,dt,TMM,TMI,TIM,TDI,"
            "a,b,c,f,g,h,p,q,r\n";
    while (getline(cin, line)) {
      const size_t first = line.find_first_not_of(" \t\r\n");
      if (first == string::npos || line[first] == '#') continue;
      istringstream fields(line);
      double lambda, mu, x, y, time, dt;
      if (!(fields >> lambda >> mu >> x >> y >> time >> dt)) {
        cerr << "bad moments input line: " << line << '\n';
        return 2;
      }
      const IndelParams params = make_params(lambda, mu, x, y);
      Moments moments(params, time, dt, 0);
      const vector<double>& T = moments.T.back();
      // Moments builds a grid 0, dt, ..., T.size()-1 grid steps; T.back() is
      // the state at grid_time.
      const double grid_time = static_cast<double>(moments.T.size() - 1) * dt;
      const double a = moments.a(T, grid_time);
      const double b = moments.b(T, grid_time);
      const double c = moments.c(T, grid_time);
      const double f = moments.f(T, grid_time);
      const double g = moments.g(T, grid_time);
      const double h = moments.h(T, grid_time);
      const double p = moments.p(T, grid_time);
      const double q = moments.q(T, grid_time);
      const double r = moments.r(T, grid_time);
      cout << lambda << ',' << mu << ',' << x << ',' << y << ','
           << grid_time << ',' << dt << ','
           << T[0] << ',' << T[1] << ',' << T[2] << ',' << T[3] << ','
           << a << ',' << b << ',' << c << ',' << f << ',' << g << ','
           << h << ',' << p << ',' << q << ',' << r << '\n';
    }
  } else if (mode == "chop") {
    cout << "lambda,mu,x,y,time,dt,max_len,n_ins,n_del,prob\n";
    while (getline(cin, line)) {
      const size_t first = line.find_first_not_of(" \t\r\n");
      if (first == string::npos || line[first] == '#') continue;
      istringstream fields(line);
      double lambda, mu, x, y, time, dt;
      int max_len;
      if (!(fields >> lambda >> mu >> x >> y >> time >> dt >> max_len)) {
        cerr << "bad chop input line: " << line << '\n';
        return 2;
      }
      const IndelParams params = make_params(lambda, mu, x, y);
      Moments moments(params, time, dt, 0);
      const vector<vector<double>> probs = moments.chopZoneLikelihoods(max_len);
      const double grid_time = static_cast<double>(moments.T.size() - 1) * dt;
      for (int i = 0; i <= max_len; ++i) {
        for (int j = 0; j <= max_len; ++j) {
          cout << lambda << ',' << mu << ',' << x << ',' << y << ','
               << grid_time << ',' << dt << ',' << max_len << ','
               << i << ',' << j << ',' << probs[i][j] << '\n';
        }
      }
    }
  } else {
    cerr << "unknown mode: " << mode << '\n';
    return 2;
  }
  return 0;
}
