#pragma once

// Why don't you come on over valarray?
#include <valarray>
#include <vector>
#include <RcppArmadillo.h>
// [[Rcpp::depends(RcppArmadillo)]]
// [[Rcpp::plugins(cpp17)]]

#include "aggregator.h"
#include "debug_msg.h"

// typedef std::pair<arma::mat, arma::mat> TaylorExpansion;

class Gradients
{
public:
  arma::uvec leaf;
  arma::uvec vertex;
  arma::uvec cnt;
  arma::vec emco;
  arma::vec coef2;

  // Gradients(const unsigned int n) {
  //   DEBUG_MSG("Gradients default constructor");
  //   leaf.zeros(n);
  //   vertex.zeros(n);
  //   Gs.zeros(n);
  //   Hs.zeros(n);
  // }

  ~Gradients()
  {
    // DEBUG_MSG("Gradients destructor");
  }

  Gradients(const arma::uvec &leaf_inp, const arma::uvec &vertex_inp, const arma::uvec &cnt_inp,
            const arma::vec &emco_inp, const arma::vec &coef2_inp)
  {
    // DEBUG_MSG("Gradients manual constructor");
    unsigned int n = leaf_inp.n_elem;
    leaf = arma::uvec{leaf_inp.memptr(), n};
    vertex = arma::uvec{vertex_inp.memptr(), n};
    cnt = arma::uvec{cnt_inp.memptr(), n};
    emco = arma::vec{emco_inp.memptr(), n};
    coef2 = arma::vec{coef2_inp.memptr(), n};
  }

  // Equivalent to aggregate(gradients_i, by = list(vertex=graph_attr(x$g)$tr2mesh,
  //                                                leaf=ids), FUN=sum)
  Gradients(const arma::vec &emco_inp, const arma::vec &coef2_inp, const arma::uvec &ids, 
            const std::vector<unsigned int> &tr2mesh)
  {
    // DEBUG_MSG("Gradients aggregate constructor");
    // const unsigned int n = tr2mesh.size();
    // DEBUG_MSG("Gradients aggregate constructor: allocated variables");
    arma::umat groupingVars = arma::join_rows(ids, arma::uvec(tr2mesh));
    arma::vec ids_num(ids.n_rows, arma::fill::ones);
    // DEBUG_MSG("Gradients aggregate constructor: defined grouping variables");
    arma::mat gradients_i_vec = arma::join_rows(ids_num, arma::join_rows(emco_inp, coef2_inp));
    // arma::mat gradients_i_vec = arma::join_rows(gradients_i.first,  gradients_i.second);
    // unsigned int levels = emco_inp.n_cols;
    // DEBUG_MSG("Gradients aggregate constructor: defined gradients_i_vec variables");
    // std::function<arma::rowvec(arma::rowvec, arma::rowvec)> myAdderFunc = [](arma::rowvec i, arma::rowvec j){return i + j;};
    // auto aggregatedGrads = groupBy(gradients_i_vec, groupingVars);
    auto aggregatedGrads = groupBy(gradients_i_vec, groupingVars);
    // DEBUG_MSG("Gradients aggregate constructor: finished aggregation");
    leaf = aggregatedGrads.second.col(0);
    vertex = aggregatedGrads.second.col(1);
    cnt = arma::conv_to<arma::uvec>::from(aggregatedGrads.first.col(0));
    emco = aggregatedGrads.first.col(1);
    coef2 = aggregatedGrads.first.col(2);
    // DEBUG_MSG("Gradients aggregate constructor: finished");
  }

  Gradients(const Gradients &gradients)
  {
    // DEBUG_MSG("Gradients copy constructor");
    // unsigned int n = gradients.leaf.n_elem;
    leaf = arma::uvec{gradients.leaf};
    vertex = arma::uvec{gradients.vertex};
    cnt = arma::uvec{gradients.cnt};
    emco = arma::vec{gradients.emco};
    coef2 = arma::vec{gradients.coef2};
  }

  Gradients filter(const unsigned int v) const
  {
    arma::uvec mask = arma::find(vertex == v);
    Gradients filtered(leaf.elem(mask), vertex.elem(mask), cnt.elem(mask), emco.elem(mask), coef2.elem(mask));
    return (filtered);
  }
};

// class Gr2adients {
// public:
//   arma::uvec leaf;
//   arma::uvec vertex;
//   arma::mat emco;
//   arma::umat cnt;
//   arma::uvec grp_flg;
//   // Gradients(const unsigned int n) {
//   //   DEBUG_MSG("Gradients default constructor");
//   //   leaf.zeros(n);
//   //   vertex.zeros(n);
//   //   Gs.zeros(n);
//   //   Hs.zeros(n);
//   // }

//   ~Gr2adients() {
//     //DEBUG_MSG("Gradients destructor");
//   }

//   Gr2adients(const arma::uvec &leaf_inp, const arma::uvec &vertex_inp, const arma::mat &emco_inp,
//             const arma::umat &cnt_inp, const arma::uvec &grp_flg_inp) {
//     //DEBUG_MSG("Gradients manual constructor");
//     unsigned int n = leaf_inp.n_elem;
//     unsigned int k = emco_inp.n_cols;
//     leaf = arma::uvec{leaf_inp.memptr(), n};
//     vertex = arma::uvec{vertex_inp.memptr(), n};
//     emco = arma::mat{emco_inp.memptr(), n, k};
//     cnt = arma::umat{cnt_inp.memptr(), n, k};
//     grp_flg = arma::uvec{grp_flg_inp.memptr(), n};
//   }

//   // Equivalent to aggregate(gradients_i, by = list(vertex=graph_attr(x$g)$tr2mesh,
//   //                                                leaf=ids), FUN=sum)
//   Gr2adients(const arma::mat &emco_inp, const std::vector<unsigned int> &tr2mesh,
//             const arma::uvec &ids, const arma::uvec &grp_ids) {
//     //DEBUG_MSG("Gradients aggregate constructor");
//     //const unsigned int n = tr2mesh.size();
//     //DEBUG_MSG("Gradients aggregate constructor: allocated variables");
//     arma::umat groupingVars(ids.n_rows, 3);
//     groupingVars.col(0) = arma::uvec(tr2mesh);
//     groupingVars.col(1) = arma::uvec(ids);
//     groupingVars.col(2) = arma::uvec(grp_ids);
//     arma::mat ids_num(ids.n_rows, 1, arma::fill::ones);
//     // DEBUG_MSG("Gradients aggregate constructor: defined grouping variables");
//     arma::mat gradients_i_vec = arma::join_rows(emco_inp, ids_num);
//     // arma::mat gradients_i_vec = arma::join_rows(gradients_i.first,  gradients_i.second);
//     unsigned int levels = emco_inp.n_cols;
//     // DEBUG_MSG("Gradients aggregate constructor: defined gradients_i_vec variables");
//     // std::function<arma::rowvec(arma::rowvec, arma::rowvec)> myAdderFunc = [](arma::rowvec i, arma::rowvec j){return i + j;};
//     // auto aggregatedGrads = groupBy(gradients_i_vec, groupingVars);
//     auto aggregatedGrads = groupBy(gradients_i_vec, groupingVars);
//     // DEBUG_MSG("Gradients aggregate constructor: finished aggregation");
//     emco = aggregatedGrads.first.cols(0, levels - 1);
//     cnt = arma::conv_to<arma::umat>::from(aggregatedGrads.first.cols(levels, (2*levels) - 1));
//     grp_flg = arma::conv_to<arma::uvec>::from(aggregatedGrads.first.cols(2*levels, (3*levels) - 1));
//     vertex = aggregatedGrads.second.col(0);
//     leaf = aggregatedGrads.second.col(1);
//     // DEBUG_MSG("Gradients aggregate constructor: finished");
//   }

//   Gr2adients(const Gr2adients &gradients) {
//     //DEBUG_MSG("Gradients copy constructor");
//     //unsigned int n = gradients.leaf.n_elem;
//     leaf = arma::uvec{gradients.leaf};
//     vertex = arma::uvec{gradients.vertex};
//     grp_flg = arma::uvec{gradients.grp_flg};
//     emco = arma::mat{gradients.emco};
//     cnt = arma::umat{gradients.cnt};
//   }

//   Gr2adients filter(const unsigned int v) const {
//     arma::uvec mask = arma::find(vertex == v);
//     Gr2adients filtered(leaf.elem(mask), vertex.elem(mask), grp_flg.elem(mask), emco.rows(mask), cnt.rows(mask));
//     return(filtered);
//   }

// };
