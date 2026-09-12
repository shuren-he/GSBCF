#include "GSBCI.h"

// [[Rcpp::export]]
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
                      int seed){
  set_rng_seed(seed);                    
  DEBUG_MSG("Entered fitGSBart");
  //Read in all values from Hyperpars
  // Learning rate
  // L2 regularization term on leaf node weights
  const double alpha_ctl = Rcpp::as<double>(Hyperpars["alpha_ctl"]);
  const double alpha_mod = Rcpp::as<double>(Hyperpars["alpha_mod"]);
  const double beta_ctl = Rcpp::as<double>(Hyperpars["beta_ctl"]);
  const double beta_mod = Rcpp::as<double>(Hyperpars["beta_mod"]);
  const double a_ctl =  Rcpp::as<double>(Hyperpars["a_ctl"]);
  const double a_mod =  Rcpp::as<double>(Hyperpars["a_mod"]);
  double b_ctl = Rcpp::as<double>(Hyperpars["b_ctl"]);
  double b_mod = Rcpp::as<double>(Hyperpars["b_mod"]);
  const unsigned int split_eps = Rcpp::as<unsigned int>(Hyperpars["split_eps"]);
  const unsigned int max_depth = Rcpp::as<unsigned int>(Hyperpars["max_depth"]);
  const double rb_ctl = Rcpp::as<double>(Hyperpars["rb_ctl"]);
  const double rb_mod = Rcpp::as<double>(Hyperpars["rb_mod"]);
  const unsigned int tree_iter_ctl  = Rcpp::as<unsigned int>(Hyperpars["tree_iter_ctl"]);
  const unsigned int tree_iter_mod  = Rcpp::as<unsigned int>(Hyperpars["tree_iter_mod"]);
  double sigmasq = Rcpp::as<double>(Modelpars["sigmasq"]);
  double tausq_ctl = Rcpp::as<double>(Modelpars["tausq_ctl"]);
  double tausq_mod = Rcpp::as<double>(Modelpars["tausq_mod"]);
  const double lambda = Rcpp::as<double>(Hyperpars["lambda"]);
  const double nu = Rcpp::as<double>(Hyperpars["nu"]);
  const double phi_init = Rcpp::as<double>(Hyperpars["phi_init"]);
  DEBUG_MSG("Read in Hyperpars");
  //Read in all values from Y, Y_ho and Graphs
  const unsigned int n = Y_train.length();
  // const unsigned int n_ho = Y_test.length();
  arma::vec Y = Rcpp::as<arma::vec>(Y_train);
  arma::uvec Z = Rcpp::as<arma::uvec>(Z_train);
  // arma::vec Y_ho = Rcpp::as<arma::vec>(Y_test);
  arma::vec gw_ctl = Rcpp::as<arma::vec>(graph_weight_ctl);
  arma::vec gw_mod = Rcpp::as<arma::vec>(graph_weight_mod);
  std::vector<double> lgw_ctl = arma::conv_to<std::vector<double>>::from(arma::log(gw_ctl));
  std::vector<double> lgw_mod = arma::conv_to<std::vector<double>>::from(arma::log(gw_mod));
  // arma::vec log_weight_vec = arma::log(Rcpp::as<arma::vec>(graphs_weight));
  // turning all the values in Graphs into RootGraphs
  // Outer vector goes from 0 < n_rounds, inner vectors go from 0 < n_graphs
  std::vector<std::vector<OST> > GraphsCtl; std::vector<std::vector<OST> > GraphsMod;
  DEBUG_MSG("Declared inputGraphs");
  if(pred_flag){
    for(Rcpp::List GraphRound : Graphs_ctl) {
      std::vector<OST> tmpGraphs;
      //DEBUG_MSG("Declared tmpGraphs");
      for(Rcpp::List GGraph : Rcpp::List(GraphRound)) {
        if(Rcpp::IntegerVector(GGraph["tr2mesh"]).length() != n) {
          Rcpp::stop("All input graphs must map every observation in Y/Y_ho to a vertex using tr2mesh/ho2mesh");
        }
        tmpGraphs.emplace_back(adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["children"])),
                              adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["mesh2tr"])),
                              adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["mesh2ho"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["tr2mesh"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["root"])));
        //DEBUG_MSG("Emplaced a tmpGraph");
      }
      GraphsCtl.emplace_back(tmpGraphs);
      //DEBUG_MSG("Emplaced tmpGraphs");
    }
    for(Rcpp::List GraphRound : Graphs_mod) {
      std::vector<OST> tmpGraphs;
      //DEBUG_MSG("Declared tmpGraphs");
      for(Rcpp::List GGraph : Rcpp::List(GraphRound)) {
        if(Rcpp::IntegerVector(GGraph["tr2mesh"]).length() != n) {
          Rcpp::stop("All input graphs must map every observation in Y/Y_ho to a vertex using tr2mesh/ho2mesh");
        }
        tmpGraphs.emplace_back(adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["children"])),
                              adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["mesh2tr"])),
                              adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["mesh2ho"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["tr2mesh"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["root"])));
        //DEBUG_MSG("Emplaced a tmpGraph");
      }
      GraphsMod.emplace_back(tmpGraphs);
      //DEBUG_MSG("Emplaced tmpGraphs");
    }
  }else{
    for(Rcpp::List GraphRound : Graphs_ctl) {
      std::vector<OST> tmpGraphs;
      //DEBUG_MSG("Declared tmpGraphs");
      for(Rcpp::List GGraph : Rcpp::List(GraphRound)) {
        if(Rcpp::IntegerVector(GGraph["tr2mesh"]).length() != n) {
          Rcpp::stop("All input graphs must map every observation in Y/Y_ho to a vertex using tr2mesh/ho2mesh");
        }
        tmpGraphs.emplace_back(adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["children"])),
                              adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["mesh2tr"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["tr2mesh"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["root"])));
        //DEBUG_MSG("Emplaced a tmpGraph");
      }
      GraphsCtl.emplace_back(tmpGraphs);
      //DEBUG_MSG("Emplaced tmpGraphs");
    }
    for(Rcpp::List GraphRound : Graphs_mod) {
      std::vector<OST> tmpGraphs;
      //DEBUG_MSG("Declared tmpGraphs");
      for(Rcpp::List GGraph : Rcpp::List(GraphRound)) {
        if(Rcpp::IntegerVector(GGraph["tr2mesh"]).length() != n) {
          Rcpp::stop("All input graphs must map every observation in Y/Y_ho to a vertex using tr2mesh/ho2mesh");
        }
        tmpGraphs.emplace_back(adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["children"])),
                              adj_list_from_R_list(Rcpp::as<Rcpp::List>(GGraph["mesh2tr"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["tr2mesh"])),
                              Rcpp::as<std::vector<unsigned int> >(Rcpp::IntegerVector(GGraph["root"])));
        //DEBUG_MSG("Emplaced a tmpGraph");
      }
      GraphsMod.emplace_back(tmpGraphs);
      //DEBUG_MSG("Emplaced tmpGraphs");
    }
  }
  DEBUG_MSG("Read in Graphs");
  fitOutput ret = fitGSBCI(Y, Z, GraphsCtl, GraphsMod, lgw_ctl, lgw_mod, ndpost, nskip, nkeep_ctl, nkeep_mod, nthreads,
                           tree_iter_ctl, tree_iter_mod, split_eps, max_depth, alpha_ctl, alpha_mod, beta_ctl, beta_mod, 
                           rb_ctl, rb_mod, nu, lambda, a_ctl, a_mod, phi_init, b_ctl, b_mod, sigmasq, tausq_ctl, tausq_mod, 
                           is_hetero, use_mscale, use_bscale, verbose);
  // Create output and return
  Rcpp::List OutputList;
  DEBUG_MSG("Creating OutputList and returning");
  if(pred_flag){
    OutputList = Rcpp::List::create(
    Rcpp::Named("mu.train") = ret.trdraw_ctl,
    Rcpp::Named("mu.test") = ret.tedraw_ctl,
    Rcpp::Named("phi.train") = ret.trdraw_mod,
    Rcpp::Named("phi.test") = ret.tedraw_mod,
    Rcpp::Named("mu.vcnt") = ret.varcnt_ctl,
    Rcpp::Named("phi.vcnt") = ret.varcnt_mod,
    Rcpp::Named("sigma") = ret.sigmadraw,
    Rcpp::Named("mu.tau") = ret.taudraw_ctl,
    Rcpp::Named("phi.tau") = ret.taudraw_mod,
    Rcpp::Named("m.out") = ret.m_out,
    Rcpp::Named("b.out") = ret.b_out,
    Rcpp::Named("tree.ctl.draws") = Rcpp::CharacterVector(ret.treelist_ctl),
    Rcpp::Named("tree.mod.draws") = Rcpp::CharacterVector(ret.treelist_mod)
    );
  }else{
    OutputList = Rcpp::List::create(
    Rcpp::Named("mu.train") = ret.trdraw_ctl,
    Rcpp::Named("phi.train") = ret.trdraw_mod,
    Rcpp::Named("mu.vcnt") = ret.varcnt_ctl,
    Rcpp::Named("phi.vcnt") = ret.varcnt_mod,
    Rcpp::Named("sigma") = ret.sigmadraw,
    Rcpp::Named("mu.tau") = ret.taudraw_ctl,
    Rcpp::Named("phi.tau") = ret.taudraw_mod,
    Rcpp::Named("m.out") = ret.m_out,
    Rcpp::Named("b.out") = ret.b_out,
    Rcpp::Named("tree.ctl.draws") = Rcpp::CharacterVector(ret.treelist_ctl),
    Rcpp::Named("tree.mod.draws") = Rcpp::CharacterVector(ret.treelist_mod)
    );
  }
  return(OutputList);
}

std::vector<std::vector<unsigned int>> adj_list_from_R_list(const Rcpp::List &adj_list) {
  // get the number of vertices in the graph
  int num_vertices = adj_list.size();

  // initialize the adjacency list
  std::vector<std::vector<unsigned int>> adj(num_vertices);

  // iterate over the vertices in the list
  for (int i = 0; i < num_vertices; i++) {
    // get the vector of child vertices for this vertex
    Rcpp::IntegerVector children = adj_list[i];

    // convert the child vector to a std::vector and add it to the adjacency list
    std::vector<unsigned int> child_vec(children.begin(), children.end());
    adj[i] = child_vec;
  }

  return adj;
}

void set_rng_seed(int seed) {
  Rcpp::Environment base = Rcpp::Environment::base_env();
  Rcpp::Function set_seed = base["set.seed"]; 
  set_seed(seed); 
  GetRNGstate(); 
  PutRNGstate();  
}