#pragma once
#include "fitGSBCI.h"

Rcpp::List GSBCI(Rcpp::NumericVector Y_train,
                      Rcpp::NumericVector Z_train,
                      const unsigned int ndpost,
                      const unsigned int nskip,
                      const unsigned int nkeep_ctl,
                      const unsigned int nkeep_mod,
                      Rcpp::List Graphs_ctl,
                      Rcpp::List Graphs_mod, 
                      Rcpp::NumericVector graph_weight_ctl,
                      Rcpp::NumericVector graph_weight_mod,
                      Rcpp::List Hyperpars,
                      Rcpp::List Modelpars,
                      const unsigned int nthreads,
                      const bool pred_flag,
                      const bool is_hetero,
                      const bool use_mscale,
                      const bool use_bscale,
                      const bool verbose,
                      int seed);

std::vector<std::vector<unsigned int>> adj_list_from_R_list(const Rcpp::List &adj_list);

void set_rng_seed(int seed);