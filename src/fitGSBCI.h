#pragma once
// #define GSBART_DEBUG
#include <vector>
#include <utility>
#include <iterator>
#include <valarray>
#include <set>
#include <ostream>
#include <stdexcept>
#include <algorithm>

// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]
#include <RcppArmadillo.h>

#ifdef _OPENMP
#include <omp.h>
#endif
// [[Rcpp::plugins(openmp)]]

#include "utilfuncs.h"
#include "debug_msg.h"

// typedef struct {
//   arma::mat trdraw;
//   arma::mat tedraw;
//   arma::umat varcnt; 
//   arma::vec sigmadraw;
//   arma::vec taudraw;
//   // arma::umat treedepth; 
//   std::string treelist;
// } fitOutput;


typedef struct {
  arma::mat trdraw_ctl;
  arma::mat trdraw_mod;
  arma::mat tedraw_ctl;
  arma::mat tedraw_mod;
  arma::umat varcnt_ctl;
  arma::umat varcnt_mod;
  arma::vec taudraw_ctl;
  arma::vec taudraw_mod;
  arma::vec sigmadraw;
  arma::vec m_out;
  arma::mat b_out;
  std::string treelist_ctl;
  std::string treelist_mod;
} fitOutput;




fitOutput fitGSBCI(arma::vec Y, arma::uvec Z, std::vector<std::vector<OST>> &GraphsCtl, std::vector<std::vector<OST>> &GraphsMod, 
                   std::vector<double> lgw_ctl, std::vector<double> lgw_mod, const unsigned int ndpost, const unsigned int nskip, 
                   const unsigned int nkeep_ctl, const unsigned int nkeep_mod, const unsigned int nthreads, const unsigned int tree_iter_ctl,
                   const unsigned int tree_iter_mod, const unsigned int split_eps, const unsigned int max_depth, const double alpha_ctl, 
                   const double alpha_mod, const double beta_ctl, const double beta_mod, const double rb_ctl, const double rb_mod, 
                   const double nu, const double lambda, const double a_ctl, const double a_mod, const double phi_init, double b_ctl, 
                   double b_mod, double sigmasq, double tausq_ctl, double tausq_mod, const bool is_hetero, const bool use_mscale, 
                   const bool use_bscale, const bool verbose);
