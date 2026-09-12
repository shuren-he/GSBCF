# library(testthat)
# library(purrr)
# library(dplyr)
# library(igraph)
# load("~/Downloads/code/test_code/UshapeCI.Rdata")
# hyperpar['tree_iter_ctl'] = 12
# hyperpar['tree_iter_mod'] = 12

# for(i in 1:length(GraphsCtl)){
#   for(j in 1:length(GraphsCtl[[i]])){
#     GraphsCtl[[i]][[j]]$mesh2tr <- GraphsCtl[[i]][[j]]$mesh2tr
#     GraphsCtl[[i]][[j]]$mesh2ho <- GraphsCtl[[i]][[j]]$mesh2ho
#     # InputGraphs[[i]][[j]]$mesh2ho <- NULL
#     GraphsCtl[[i]][[j]]$mesh2tr <- NULL
#     GraphsCtl[[i]][[j]]$mesh2ho <- NULL
#     GraphsCtl[[i]][[j]]$ho2mesh <- NULL
#   }
# }


# for(i in 1:length(GraphsMod)){
#   for(j in 1:length(GraphsMod[[i]])){
#     GraphsMod[[i]][[j]]$mesh2tr <- GraphsMod[[i]][[j]]$mesh2tr
#     GraphsMod[[i]][[j]]$mesh2ho <- GraphsMod[[i]][[j]]$mesh2ho
#     # InputGraphs[[i]][[j]]$mesh2ho <- NULL
#     GraphsMod[[i]][[j]]$mesh2tr <- NULL
#     GraphsMod[[i]][[j]]$mesh2ho <- NULL
#     GraphsMod[[i]][[j]]$ho2mesh <- NULL
#   }
# }


# GSB_causal = GSBCI(Y_scale, sim$z, 50, 15, 50, 50, GraphsCtl, GraphsMod, graphs_weight_ctl, 
#                    graphs_weight_mod, hyperpar, modelpar, nthreads = 7, pred_flag = F, 
#                    verbose = T, use_mscale = F, use_bscale = T, seed = 1234)
# # save(GSB_causal, file = "~/Downloads/code/test_code/GSB_causal.Rdata")

# print(mean((colMeans(GSB_causal$mu.train)*sdy + muy - sim$mu)^2))

# print(mean((colMeans(GSB_causal$phi.train)*sdy - sim$tau)^2))

library(testthat)
library(purrr)
library(dplyr)
library(igraph)

load("~/Downloads/code/spatial casual/Power Plant/PowerPlantbciest.RData")
load("~/Downloads/code/spatial casual/Power Plant/analysis_dat.RData")

bsbci <- function(Y_train, Z_train, GraphsCtl, GraphsMod, ndpost, nskip, nkeep_ctl = ndpost,
                  nkeep_mod = ndpost, graphs_weight_ctl = rep(1/length(GraphsCtl[[1]]), length(GraphsCtl[[1]])),
                  graphs_weight_mod = rep(1/length(GraphsMod[[1]]), length(GraphsMod[[1]])),  hyperpar = NULL,
                  modelpar = NULL, nthreads = 1, use_mscale = FALSE, use_bscale = TRUE, verbose = FALSE, seed = 1234){
  n.train = length(Y_train)
  pred_flag = !is.null(GraphsCtl[[1]][[1]]$mesh2ho)
  if(!pred_flag){Z_test = c(1)}
  if(length(graphs_weight_ctl)!=length(GraphsCtl[[1]])){
    stop("The dimension of weight of graphs should match with the number of graphs for mu trees")
  }
  if(length(graphs_weight_mod)!=length(GraphsMod[[1]])){
    stop("The dimension of weight of graphs should match with the number of graphs for phi trees")
  }
  if(nkeep_ctl > ndpost*length(GraphsCtl)){
    stop("nkeep_ctl should be smaller than ndpost * number of control graph sets")
  }
  if(nkeep_mod > ndpost*length(GraphsMod)){
    stop("nkeep_mod should be smaller than ndpost * number of modification graph sets")
  }
  sdy = sqrt(var(Y_train))
  muy = mean(Y_train)
  yscale = (Y_train-muy)/sdy
  ntreesctl = length(GraphsCtl); ntreesmod = length(GraphsMod)
  # GGraph["children"], GGraph["mesh2tr"], GGraph["mesh2ho"],
  # GGraph["tr2mesh"], GGraph["ho2mesh"], GGraph["root"]
  if(!is.null(hyperpar)){
    hyperpar_names = names(hyperpar)
    if(!("alpha_ctl" %in% hyperpar_names)){ hyperpar["alpha_ctl"] = 0.95}
    if(!("alpha_mod" %in% hyperpar_names)){ hyperpar["alpha_mod"] = 0.25}
    if(!("beta_ctl" %in% hyperpar_names)){hyperpar["beta_ctl"] = 2}
    if(!("beta_mod" %in% hyperpar_names)){hyperpar["beta_mod"] = 3}
    if(!("a_ctl" %in% hyperpar_names)){ hyperpar["a_ctl"] =  3 }
    if(!("a_mod" %in% hyperpar_names)){ hyperpar["a_mod"] =  3 }
    if(!("b_ctl" %in% hyperpar_names)){ hyperpar["b_ctl"] =  0.5*stats::var(yscale)/ntreesctl }
    if(!("b_mod" %in% hyperpar_names)){ hyperpar["b_mod"] =  0.5*stats::var(yscale)/ntreesmod }
    if(!("rb_ctl" %in% hyperpar_names)){hyperpar["rb_ctl"] = 0.5}
    if(!("rb_mod" %in% hyperpar_names)){hyperpar["rb_mod"] = 0.5}
    if(!("tree_iter_ctl" %in% hyperpar_names)){hyperpar["tree_iter_ctl"] = 12}
    if(!("tree_iter_mod" %in% hyperpar_names)){hyperpar["tree_iter_mod"] = 12}
    if(!("nu" %in% hyperpar_names)){hyperpar["nu"] = 3}
    if(!("lambda" %in% hyperpar_names)){hyperpar["lambda"] = stats::var(yscale)*stats::qchisq(0.1, hyperpar[['nu']])/hyperpar[['nu']]}
    if(!("split_eps" %in% hyperpar_names)){ hyperpar["split_eps"] = 0}
    if(!("max_depth" %in% hyperpar_names)){ hyperpar["max_depth"] = 6}
  }else{
    hyperpar = list(alpha_ctl = 0.95, alpha_mod = 0.25, beta_ctl = 2, beta_mod = 3, a_ctl = 3, a_mod = 3,
                   rb_ctl = 0.5, rb_mod = 0.5, tree_iter_ctl = 12, tree_iter_mod = 12, nu = 3, split_eps = 0, max_depth = 6)
    hyperpar["b_ctl"] = 0.5* stats::var(yscale)/ntreesctl
    hyperpar["b_mod"] = 0.5* stats::var(yscale)/ntreesmod
    hyperpar["lambda"] = stats::var(yscale)*stats::qchisq(0.1, hyperpar[['nu']])/hyperpar[['nu']]

  }
  if(!is.null(modelpar)){
    modelpar_names = names(modelpar)
    if(!("tausq_ctl" %in% modelpar_names)){
      ctl_sd = 2; modelpar["tausq_ctl"] = ctl_sd^2/ntreesctl
    }
    if(!("tausq_mod" %in% modelpar_names)){
      mod_sd = 1/ifelse(use_bscale,0.674,1); modelpar["tausq_mod"] = mod_sd^2/ntreesmod
    }
    if(!("sigmasq" %in% modelpar_names)){modelpar["sigmasq"] = stats::var(yscale)}
  }else{
    ctl_sd = 2;  mod_sd = 1/ifelse(use_bscale,0.674,1);
    modelpar = list(tausq_ctl = ctl_sd^2/ntreesctl,
                    tausq_mod = mod_sd^2/ntreesmod,
                    sigmasq = stats::var(yscale))
  }
  output = GSBCI(yscale, Z_train, ndpost, nskip, nkeep_ctl, nkeep_mod, GraphsCtl,
                 GraphsMod, graphs_weight_ctl, graphs_weight_mod, hyperpar, modelpar,
                 nthreads, pred_flag, use_mscale, use_bscale, verbose, seed)
  if(!pred_flag){
    output$mu.train = output$mu.train * sdy + muy
    output$mu.test = output$mu.test * sdy + muy
    output$phi.train = output$phi.train * sdy
    output$phi.test = output$phi.test * sdy
    output$mu.train.mean = colMeans(output$mu.train)
    output$mu.test.mean = colMeans(output$mu.test)
    output$phi.train.mean = colMeans(output$phi.train)
    output$phi.test.mean = colMeans(output$phi.test)
    if(use_bscale){ output$phi.tau = NULL  }
    else{ output$b.out = NULL}
    if(use_mscale){ output$mu.tau = NULL }
    else{ output$m.out = NULL }
  }else{
    output$mu.train = output$mu.train * sdy + muy
    output$phi.train = output$phi.train * sdy
    output$mu.train.mean = colMeans(output$mu.train)
    output$phi.train.mean = colMeans(output$phi.train)
    if(use_bscale){ output$phi.tau = NULL  }
    else{ output$b.out = NULL}
    if(use_mscale){ output$mu.tau = NULL }
    else{ output$m.out = NULL }
  }
  return(output)
}


pwpgsbci <- bsbci(analysis_dat$mean4maxOzone[c(1:400)], Z[c(1:400)], GraphsCtl = Graphs_ctl, GraphsMod = Graphs_tmp, 50, 15, 50, 50, graphs_weight_ctl, graphs_weight, nthreads = 7, verbose = T)
