#include "fitGSBCI.h"

fitOutput fitGSBCI(arma::vec Y, arma::uvec Z, std::vector<std::vector<OST>> &GraphsCtl, std::vector<std::vector<OST>> &GraphsMod, std::vector<double> lgw_ctl, 
                   std::vector<double> lgw_mod, const unsigned int ndpost, const unsigned int nskip, const unsigned int nkeep_ctl, const unsigned int nkeep_mod,
                   const unsigned int nthreads, const unsigned int tree_iter_ctl, const unsigned int tree_iter_mod, const unsigned int split_eps,
                   const unsigned int max_depth, const double alpha_ctl, const double alpha_mod, const double beta_ctl, const double beta_mod, const double rb_ctl,
                   const double rb_mod, const double nu, const double lambda, const double a_ctl, const double a_mod, const double phi_init, double b_ctl, 
                   double b_mod, double sigmasq, double tausq_ctl, double tausq_mod, const bool is_hetero, const bool use_mscale, const bool use_bscale, const bool verbose)
{
  DEBUG_MSG("Entered GSBart");
#ifdef _OPENMP
  if (nthreads > 0)
  {
    omp_set_num_threads(nthreads);
  }
  else
  {
    omp_set_num_threads(1);
  }
  DEBUG_MSG("Max num OMP threads: " << nthreads);
#endif
  const unsigned int n = Y.n_elem;
  const unsigned int n_ho = GraphsCtl[0][0].numTest();
  // const unsigned int n_ho = Y_ho.n_elem;
  DEBUG_MSG("Read in Y, Y_ho");
  double tausq_init_ctl = tausq_ctl;
  double tausq_init_mod = tausq_mod;
  double sigmasq_init = sigmasq;
  unsigned int ngraphs_ctl = GraphsCtl[0].size();
  unsigned int ngraphs_mod = GraphsMod[0].size();
  // turning all the values in Graphs into RootGraphs
  // Outer vector goes from 0 < n_rounds, inner vectors go from 0 < n_graphs
  unsigned int ntrees_ctl = GraphsCtl.size();
  unsigned int ntrees_mod = GraphsMod.size();
  arma::vec phi(n, arma::fill::zeros);
  arma::vec phi_ctl(n, arma::fill::zeros);
  arma::vec phi_mod(n, arma::fill::zeros);
  arma::mat mu_ctl_mat(n, ntrees_ctl, arma::fill::zeros);
  arma::mat mu_mod_mat(n, ntrees_mod, arma::fill::zeros);
  arma::mat mu_ctl_new_mat(n_ho, ntrees_ctl, arma::fill::zeros);
  arma::mat mu_mod_new_mat(n_ho, ntrees_mod, arma::fill::zeros);
  arn gen; std::vector<unsigned int> sample_iters_ctl;
  double step = static_cast<double>(ndpost) * ntrees_ctl / nkeep_ctl;
  for (unsigned int i = 1; i <= nkeep_ctl; ++i) {
      unsigned int sample_iter = std::round(i * step) - 1; 
      // if (sample_iter > total_iterations) sample_iter = total_iterations;
      sample_iters_ctl.push_back(sample_iter);
  }
  std::vector<unsigned int> sample_iters_mod;
  step = static_cast<double>(ndpost) * ntrees_mod / nkeep_mod;
  for (unsigned int i = 1; i <= nkeep_mod; ++i) {
      unsigned int sample_iter = std::round(i * step) - 1; 
      // if (sample_iter > total_iterations) sample_iter = total_iterations;
      sample_iters_mod.push_back(sample_iter);
  }
  arma::vec m_out(nkeep_ctl, arma::fill::zeros);
  arma::mat b_out(nkeep_mod, 2, arma::fill::zeros);
  arma::vec sigmadraw((ndpost + nskip), arma::fill::zeros);
  arma::vec taudraw_ctl((ndpost + nskip), arma::fill::zeros);
  arma::vec taudraw_mod((ndpost + nskip), arma::fill::zeros);
  arma::mat trdraw_mod(nkeep_mod, n, arma::fill::zeros);
  arma::mat trdraw_ctl(nkeep_ctl, n, arma::fill::zeros);
  arma::mat tedraw_mod(nkeep_mod, n_ho, arma::fill::zeros);
  arma::mat tedraw_ctl(nkeep_ctl, n_ho, arma::fill::zeros);
  arma::uvec train_cids(n, arma::fill::zeros);
  arma::uvec test_cids(n_ho, arma::fill::zeros);
  std::vector<tree> Ptree_ctl_lst(ntrees_ctl);
  std::vector<tree> Ptree_mod_lst(ntrees_mod);
  arma::umat varcnt_ctl(ndpost, ngraphs_ctl, arma::fill::zeros);
  arma::umat varcnt_mod(ndpost, ngraphs_mod, arma::fill::zeros);
  std::vector<std::vector<double>> mu_ctl_lst(ntrees_ctl);
  std::vector<std::vector<double>> mu_mod_lst(ntrees_mod);
  // std::vector<std::vector<unsigned int> > tree_iter_ctl(ntrees_ctl, std::vector<unsigned int>(n, 0));
  // arma::umat treedepth(ndpost, ntrees, arma::fill::zeros);
  std::vector<unsigned int> vcnt_ctl(ngraphs_ctl, 0);
  std::vector<unsigned int> vcnt_mod(ngraphs_mod, 0);
  double bscale_prec = 2;
  double mscale_prec = 1;
  double bscale0 = -0.5;
  double bscale1 = 0.5;
  double mscale = 1.0;
  unsigned int drawcnt_ctl = 0;
  unsigned int drawcnt_mod = 0;
  arma::uvec idx1 = arma::find(Z == 1);
  std::stringstream treess_ctl;
  std::stringstream treess_mod; // string stream to write trees to
  treess_ctl.precision(10);
  treess_ctl << nkeep_ctl << " " << ntrees_ctl << " " << ngraphs_ctl << endl;
  treess_mod.precision(10);
  treess_mod << nkeep_mod << " " << ntrees_mod << " " << ngraphs_mod << endl;
  for (unsigned int round = 0; round < (ndpost + nskip); round++)
  {
    if (round == 1)
    {
      tausq_ctl = tausq_init_ctl;
      tausq_mod = tausq_init_mod;
      sigmasq = sigmasq_init;
    }
    for (unsigned int m = 0; m < ntrees_ctl; m++)
    {
      bool keepdraw = false;
      if((sample_iters_ctl.size() > 0) && (round >(nskip-1))){
        if(sample_iters_ctl[0] == (round - nskip)*ntrees_ctl + m){
          keepdraw = true; sample_iters_ctl.erase(sample_iters_ctl.begin());
        }
      }
      // keepdraw = (unsigned int)nkeep_ctl && ((((round - nskip) * ntrees_ctl + m + 1) % nskip_ctl) == 0) && (round > (nskip - 1));
      DEBUG_MSG("Calculating gradients_i");
      arma::vec muhat = mu_ctl_mat.col(m);
      arma::vec muhat_ho = mu_ctl_new_mat.col(m);
      phi_ctl -=(mscale * muhat); 
      arma::vec em = Y - (phi - (mscale * muhat));
      if (round == 0)
      {
        sigmasq = sigmasq_init/std::pow((double)ntrees_ctl, 2.0);
        arma::vec coef = arma::vec(n, arma::fill::value(bscale0));
        coef(idx1).fill(bscale1);
        em = (Y -  coef * phi_init) / (ntrees_ctl);
      }
      arma::vec coef = arma::vec(n, arma::fill::value(mscale));
      arma::vec emco = em % coef; arma::vec coef2 = arma::square(coef);
      ProposeMove(GraphsCtl[m], emco, coef2, train_cids, test_cids, Ptree_ctl_lst[m], lgw_ctl, sigmasq,
                  tausq_ctl, alpha_ctl, beta_ctl, tree_iter_ctl, max_depth, split_eps, rb_ctl, gen);
      drmu(Ptree_ctl_lst[m], emco, coef2, muhat, muhat_ho, train_cids, test_cids,
           mu_ctl_lst[m], sigmasq, tausq_ctl, gen);
      mu_ctl_mat.col(m) = muhat;
      mu_ctl_new_mat.col(m) = muhat_ho;
      phi_ctl += (mscale * muhat);
      phi = phi_ctl + phi_mod;
      // drsigmasq(Y, phi, sigmasq, nu, lambda, gen);
      train_cids.fill(0); test_cids.fill(0);
      if (keepdraw)
      {
        arma::vec bvec = arma::vec(n, arma::fill::value(bscale0));
        bvec(idx1).fill(bscale1);
        trdraw_ctl.row(drawcnt_ctl) = arma::conv_to<arma::rowvec>::from(phi_ctl + (phi_mod / bvec) * bscale0);
        arma::vec psi_ho_ctl = arma::sum(mu_ctl_new_mat, 1);
        arma::vec psi_ho_mod = arma::sum(mu_mod_new_mat, 1);
        tedraw_ctl.row(drawcnt_ctl) = arma::conv_to<arma::rowvec>::from(mscale * psi_ho_ctl + psi_ho_mod * bscale0);
        m_out(drawcnt_ctl) = mscale;
        drawcnt_ctl++;
      }
    }
    // if(round == 1) {
    //    tausq_mod = tausq_init_mod;
    // }
    for (unsigned int m = 0; m < ntrees_mod; m++)
    {
      bool keepdraw = false;
      if((sample_iters_mod.size() > 0) && (round >(nskip-1))){
        if(sample_iters_mod[0] == (round - nskip)*ntrees_mod + m){
          keepdraw = true; sample_iters_mod.erase(sample_iters_mod.begin());
        }
      }
      DEBUG_MSG("Calculating gradients_i");
      arma::vec muhat = mu_mod_mat.col(m);
      arma::vec muhat_ho = mu_mod_new_mat.col(m);
      arma::vec coef = arma::vec(n, arma::fill::value(bscale0));
      coef(idx1).fill(bscale1);
      arma::vec coef_ho = arma::vec(n_ho, arma::fill::value(bscale0));
      phi_mod -= (coef % muhat);  phi -= (coef % muhat);
      arma::vec em = Y - phi;
      if (round == 0)
      {
        // tausq_mod = tausq_init_mod * std::pow((double)ntrees_mod, 2.0);
        sigmasq = sigmasq_init/std::pow((double)ntrees_mod, 2.0);
        em = (Y - mscale * arma::sum(mu_ctl_mat, 1)) / ntrees_mod;
      }
      arma::vec emco = em % coef;
      arma::vec coef2 = arma::square(coef);
      if(is_hetero){
        ProposeMove(GraphsMod[m], emco, coef2, train_cids, test_cids, Ptree_mod_lst[m], lgw_mod, sigmasq,
                    tausq_mod, alpha_mod, beta_mod, tree_iter_mod, max_depth, split_eps, rb_mod, gen);
      }
      drmu(Ptree_mod_lst[m], emco, coef2, muhat, muhat_ho, train_cids,
           test_cids, mu_mod_lst[m], sigmasq, tausq_mod, gen);
      mu_mod_mat.col(m) = muhat;
      mu_mod_new_mat.col(m) = muhat_ho;
      phi_mod += (coef % muhat); 
      phi = phi_ctl + phi_mod;
      // drsigmasq(Y, phi, sigmasq, nu, lambda, gen);
      train_cids.fill(0); test_cids.fill(0);
      if (keepdraw)
      {
        arma::vec bvec = arma::vec(n, arma::fill::value(bscale0));
        bvec(idx1).fill(bscale1);
        arma::vec bvec_ho = arma::vec(n_ho, arma::fill::value(bscale0));
        trdraw_mod.row(drawcnt_mod) = arma::conv_to<arma::rowvec>::from(phi_mod / bvec * (bscale1 - bscale0));
        arma::vec psi_ho_mod = arma::sum(mu_mod_new_mat, 1);
        tedraw_mod.row(drawcnt_mod) = arma::conv_to<arma::rowvec>::from(psi_ho_mod * (bscale1 - bscale0));
        b_out.row(drawcnt_mod) = {bscale0, bscale1};
        drawcnt_mod++;
      }
    }
    if(use_mscale)
    {
      double mscale_org = mscale;
      drmscale(Y, Z, phi_ctl, phi_mod, mscale, mscale_prec, sigmasq, gen);
      phi_ctl *= (mscale / mscale_org);
    }else{
      drtausq(mu_ctl_lst, tausq_ctl, a_ctl, b_ctl, gen);
    }
    if(use_bscale)
    {
      double bscale0_org = bscale0; double bscale1_org = bscale1;
      drbscale(Y, Z, phi_ctl, phi_mod, bscale0, bscale1, bscale_prec, sigmasq, gen);
      arma::vec bratio(Z.n_elem, arma::fill::value(bscale0 / bscale0_org));
      bratio.elem(idx1).fill(bscale1 / bscale1_org);
      phi_mod = phi_mod % bratio;
    }else{
      drtausq(mu_mod_lst, tausq_mod, a_mod, b_mod, gen);
    }
    drsigmasq(Y, phi, sigmasq, nu, lambda, gen);
    // b_ctl = 0.5 * arma::var(phi_ctl) / ((double)ntrees_ctl);
    // b_mod = 0.5 * arma::var(phi_mod) / ((double)ntrees_mod);
    taudraw_ctl[round] = std::sqrt(tausq_ctl);
    taudraw_mod[round] = std::sqrt(tausq_mod);
    sigmadraw[round] = std::sqrt(sigmasq);
    for (unsigned int m = 0; m < ntrees_ctl; ++m)
    {
      Ptree_ctl_lst[m].varcount(vcnt_ctl);
    }
    for (unsigned int m = 0; m < ntrees_mod; ++m)
    {
      Ptree_mod_lst[m].varcount(vcnt_mod);
    }
    if (verbose)
    {
      printf("*****Iteration %u done\n", (round + 1));
      printf("*****Number of splits for each control graph\n");
      Rcpp::Rcout << arma::conv_to<arma::urowvec>::from(vcnt_ctl) << std::endl;
      printf("*****Number of splits for each moderate graph\n");
      Rcpp::Rcout << arma::conv_to<arma::urowvec>::from(vcnt_mod) << std::endl;
      if(use_bscale){
        printf("*****bscale0: %.3f, bscale1: %.3f\n", bscale0, bscale1);
      }
      if(use_mscale){
        printf("*****mscale: %.3f\n", mscale);
      }
    }
    if (round >= nskip)
    {
      varcnt_ctl.row(round - nskip) = arma::conv_to<arma::urowvec>::from(vcnt_ctl);
      for (unsigned int m = 0; m < ntrees_ctl; ++m)
      {
        treess_ctl << Ptree_ctl_lst[m];
      }
      varcnt_mod.row(round - nskip) = arma::conv_to<arma::urowvec>::from(vcnt_mod);
      for (unsigned int m = 0; m < ntrees_mod; ++m)
      {
        treess_mod << Ptree_mod_lst[m];
      }
    }
    std::fill(vcnt_ctl.begin(), vcnt_ctl.end(), 0);
    std::fill(vcnt_mod.begin(), vcnt_mod.end(), 0);
    for (unsigned int m = 0; m < ntrees_ctl; ++m)
    {
      Ptree_ctl_lst[m].tonull();
    }
    for (unsigned int m = 0; m < ntrees_mod; ++m)
    {
      Ptree_mod_lst[m].tonull();
    }
  }
  fitOutput ret = {
      /*.trdraw_ctl =*/trdraw_ctl,
      /*.trdraw_mod =*/trdraw_mod,
      /*.tedraw_ctl =*/tedraw_ctl,
      /*.tedraw_mod =*/tedraw_mod,
      /*.varcnt_ctl =*/varcnt_ctl,
      /*.varcnt_mod =*/varcnt_mod,
      /*.taudraw_ctl =*/taudraw_ctl,
      /*.taudraw_mod =*/taudraw_mod,
      /*.sigmadraw =*/sigmadraw,
      /*.m_out =*/m_out,
      /*.b_out =*/b_out,
      /*.treelist_ctl =*/treess_ctl.str(),
      /*.treelist_mod =*/treess_mod.str()};
  return (ret);
}
