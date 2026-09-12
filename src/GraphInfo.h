#pragma once

#ifdef _OPENMP
#include <omp.h>
#endif
// [[Rcpp::plugins(openmp)]]
#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]

class GraphInfo {
public:
  unsigned int nc; // Row index: one for each leaf node/cluster in the decision tree
  // unsigned int k; // Column index: one for each response dimension (1 for MSE/binary classification)
  unsigned int vtx; // Column index: one for each vertex
  arma::mat emco_R;
  arma::mat coef2_R;
  arma::umat cnt_R;
  arma::umat Prop; // whether a split is proper or not

  
  GraphInfo(const unsigned int nc_inp, const unsigned int v_inp):nc(nc_inp), vtx(v_inp) {
    emco_R = arma::mat(nc_inp, v_inp, arma::fill::zeros);
    coef2_R = arma::mat(nc_inp, v_inp, arma::fill::zeros);
    cnt_R = arma::umat(nc_inp, v_inp, arma::fill::zeros);
    Prop = arma::umat(nc_inp, v_inp, arma::fill::zeros);
  }
  
  GraphInfo(const GraphInfo &other):nc(other.nc), vtx(other.vtx){
    emco_R = other.emco_R;
    coef2_R = other.coef2_R;
    cnt_R = other.cnt_R;
    Prop = other.Prop;
  }
  
  GraphInfo& operator=(const GraphInfo &other){
    vtx = other.vtx;
    nc = other.nc;
    emco_R = other.emco_R;
    coef2_R = other.coef2_R;
    cnt_R = other.cnt_R;
    Prop = other.Prop;
    return *this;
  }
  
  GraphInfo operator+(const GraphInfo &other) const {
    GraphInfo result(nc, vtx);
    result.emco_R = emco_R + other.emco_R;
    result.coef2_R = coef2_R + other.coef2_R;
    result.cnt_R = cnt_R + other.cnt_R;
    result.Prop = Prop + other.Prop;
    return(result);
  }
  
  GraphInfo& operator+=(const GraphInfo &other) {
    emco_R += other.emco_R;
    coef2_R += other.coef2_R;
    cnt_R += other.cnt_R;
    Prop += other.Prop;
    return *this;
  }
};


// class Gr2aphInfo {
// public:
//   unsigned int nc; // Row index: one for each leaf node/cluster in the decision tree
//   unsigned int nid; // Column index: one for each response dimension (1 for MSE/binary classification)
//   unsigned int vtx; // Column index: one for each vertex
//   arma::cube emco_R;
//   arma::cube cnt_R;
//   arma::umat Prop; // whether a split is proper or not

//   Gr2aphInfo(const unsigned int nc_inp, const unsigned int nid_inp, const unsigned int v_inp):nc(nc_inp), nid(nid_inp), vtx(v_inp) {
//     emco_R = arma::cube(nc_inp, nid_inp, v_inp, arma::fill::zeros);
//     cnt_R = arma::cube(nc_inp, nid_inp, v_inp, arma::fill::zeros);
//     Prop = arma::umat(nc_inp, v_inp, arma::fill::zeros);
//   }

//   Gr2aphInfo(const Gr2aphInfo &other):nc(other.nc), nid(other.nid), vtx(other.vtx){
//     emco_R = other.emco_R;
//     cnt_R = other.cnt_R;
//     Prop = other.Prop;
//   }
  
//   Gr2aphInfo& operator=(const Gr2aphInfo &other){
//     vtx = other.vtx;
//     nc = other.nc;
//     nid = other.nid;
//     emco_R = other.emco_R;
//     cnt_R = other.cnt_R;
//     Prop = other.Prop;
//     return *this;
//   }

//   Gr2aphInfo operator+(const Gr2aphInfo &other) const {
//     Gr2aphInfo result(nc, nid, vtx);
//     result.emco_R = emco_R + other.emco_R;
//     result.cnt_R = cnt_R + other.cnt_R;
//     result.Prop = Prop + other.Prop;
//     return(result);
//   }

//   Gr2aphInfo& operator+=(const Gr2aphInfo &other) {
//     emco_R += other.emco_R;
//     cnt_R += other.cnt_R;
//     Prop += other.Prop;
//     return *this;
//   }
// };


#ifdef _OPENMP
#pragma omp declare reduction( + : GraphInfo : omp_out = omp_out + omp_in ) initializer (omp_priv=omp_orig)
#endif

