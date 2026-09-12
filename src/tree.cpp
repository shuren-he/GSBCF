#include "tree.h"

    //--------------------
    // node id
unsigned int tree::nid() const
{
   if (!p)
      return 1; // if you don't have a parent, you are the top
   if (this == p->l)
      return 2 * (p->nid()); // if you are a left child
   else
      return 2 * (p->nid()) + 1; // else you are a right child
}
//--------------------
tree::tree_p tree::getptr(unsigned int nid)
{
   if (this->nid() == nid)
      return this; // found it
   if (l == 0)
      return 0; // no children, did not find it
   tree_p lp = l->getptr(nid);
   if (lp)
      return lp; // found on left
   tree_p rp = r->getptr(nid);
   if (rp)
      return rp; // found on right
   return 0;     // never found it
}

tree::tree_p tree::getpbtr(unsigned int lid)
{
   if ((this->getlid() == lid)&&(l==0))
      return this; // found it
   if (l == 0)
      return 0; // no children, did not find it
   tree_p lp = l->getpbtr(lid);
   if (lp)
      return lp; // found on left
   tree_p rp = r->getpbtr(lid);
   if (rp)
      return rp; // found on right
   return 0;     // never found it
}

//--------------------
// add children to  bot node nid
bool tree::birth(unsigned int nid, unsigned int v, unsigned int c, double esn, unsigned int lidr, unsigned int ltyl, unsigned int ltyr)
{
   tree_p np = getptr(nid);
   if (np == 0)
   {
      cout << "error in birth: bottom node not found\n";
      return false; // did not find note with that nid
   }
   if (np->l != 0)
   {
      cout << "error in birth: found node has children\n";
      return false; // node is not a bottom node
   }

   // add children to bottom node np
   tree_p l = new tree;
   // l->theta=thetal;
   unsigned int lidl = np->lid;
   l->lid = lidl; l->lty = ltyl;
   tree_p r = new tree;
   // r->theta=thetar;
   r->lid = lidr; r->lty = ltyr;
   np->l = l;
   np->r = r;
   np->v = v;
   np->c = c;
   np->esn = esn;
   np->lid = 0;
   np->lty = 0;
   l->p = np;
   r->p = np;
   return true;
}
//--------------------
// depth of node
unsigned int tree::depth()
{
   if (!p)
      return 0; // no parents
   else
      return (1 + p->depth());
}
//--------------------
// tree size
unsigned int tree::treesize()
{
   if (l == 0)
      return 1; // if bottom node, tree size is 1
   else
      return (1 + l->treesize() + r->treesize());
}
//--------------------
// node type
char tree::ntype()
{
   // t:top, b:bottom, i:internal
   if (!p)
      return 't';
   if (!l)
      return 'b';
   return 'i';
}

// merge type

char tree::mtype()
{
   // n:no grandchildren, f:four grandchildren, t:two grandchildren, b:bottom
   if(!l)
      return 'b';
   if (!(l->l) && !(r->l))
      return 'n';
   if((l->l)&&(r->l))
      return 'f';
   return 't';
}


//--------------------
// print out tree(pc=true) or node(pc=false) information
void tree::pr(bool pc)
{
   unsigned int d = depth();
   unsigned int id = nid();

   unsigned int pid;
   if (!p)
      pid = 0; // parent of top node
   else
      pid = p->nid();

   std::string pad(2 * d, ' ');
   std::string sp(", ");
   if (pc && (ntype() == 't'))
      cout << "tree size: " << treesize() << std::endl;
   cout << pad << "(id,parent): " << id << sp << pid;
   cout << sp << "(v,c): " << v << sp << c;
   cout << sp << "mu: " << mu;
   cout << sp << "type: " << ntype();
   cout << sp << "depth: " << depth();
   cout << sp << "pointer: " << this << std::endl;

   if (pc)
   {
      if (l)
      {
         l->pr(pc);
         r->pr(pc);
      }
   }
}
//--------------------
// kill children of nog node nid
bool tree::death(unsigned int nid)
{
   tree_p nb = getptr(nid);
   if (nb == 0)
   {
      cout << "error in death, nid invalid\n";
      return false;
   }
   if (nb->isnog())
   {
      // do not whether this will be problemetic, need to be test;
      unsigned int lidl = (nb->l)->lid;
      nb->lid = lidl;
      delete nb->l;
      delete nb->r;
      nb->l = 0;
      nb->r = 0;
      nb->v = 0;
      nb->c = 0;
      nb->esn = 0;
      nb->mu = 0;
      nb->lty = 0;
      return true;
   }
   else
   {
      cout << "error in death, node is not a nog node\n";
      return false;
   }
}
//--------------------
// is the node a nog node
bool tree::isnog()
{
   bool isnog = true;
   if (l)
   {
      if (l->l || r->l)
         isnog = false; // one of the children has children.
   }
   else
   {
      isnog = false; // no children
   }
   return isnog;
}
//--------------------
unsigned int tree::nnogs()
{
   if (!l)
      return 0; // bottom node
   if (l->l || r->l)
   { // not a nog
      return (l->nnogs() + r->nnogs());
   }
   else
   { // is a nog
      return 1;
   }
}
//--------------------
unsigned int tree::nbots()
{
   if (l == 0)
   { // if a bottom node
      return 1;
   }
   else
   {
      return l->nbots() + r->nbots();
   }
}
//--------------------
// get bottom nodes
void tree::getbots(npv &bv)
{
   if (l)
   { // have children
      l->getbots(bv);
      r->getbots(bv);
   }
   else
   {
      bv.push_back(this);
   }
}

//--------------------
// get splittable bottom nodes
void tree::getsbots(npv &bv)
{
   if(l)
   { // have children
      l->getsbots(bv);
      r->getsbots(bv);
   }
   else if(this->getlty() == 0)
   {
      bv.push_back(this);
   }
}
//--------------------
// get nog nodes
void tree::getnogs(npv &nv)
{
   if (l)
   { // have children
      if ((l->l) || (r->l))
      { // have grandchildren
         if (l->l)
            l->getnogs(nv);
         if (r->l)
            r->getnogs(nv);
      }
      else
      {
         nv.push_back(this);
      }
   }
}

//--------------------
// get all nodes
void tree::getnodes(npv &v)
{
   v.push_back(this);
   if (l)
   {
      l->getnodes(v);
      r->getnodes(v);
   }
}
void tree::getnodes(cnpv &v) const
{
   v.push_back(this);
   if (l)
   {
      l->getnodes(v);
      r->getnodes(v);
   }
}

/*
//--------------------
tree::tree_p tree::bn(double *x, xinfo& xi) // find the bottom node where the variable v of the x's observation falls into
{
   if(l==0) return this; //no children
   if(x[v] < xi[v][c]) {
      return l->bn(x,xi);
   } else {
      return r->bn(x,xi);
   }
}
//--------------------
//find region for a given variable

void tree::rg(unsigned int v, int* L, int* U)
{
   if(this->p==0)  {
      return;
   }
   if((this->p)->v == v) { //does my parent use v?
      if(this == p->l) { //am I left or right child
         if((int)(p->c) <= (*U)) *U = (p->c)-1;
         p->rg(v,L,U);
      } else {
         if((int)(p->c) >= *L) *L = (p->c)+1;
         p->rg(v,L,U);
      }
   } else {
      p->rg(v,L,U);
   }
}
*/
//--------------------

// cut back to one node
void tree::tonull()
{
   unsigned int ts = treesize();
   // loop invariant: ts>=1
   while (ts > 1)
   { // if false ts=1
      npv nv;
      getnogs(nv);
      for (unsigned int i = 0; i < nv.size(); i++)
      {
         delete nv[i]->l;
         delete nv[i]->r;
         nv[i]->l = 0;
         nv[i]->r = 0;
      }
      ts = treesize(); // make invariant true
   }
   mu = 0.0;
   v=0;c=0;
   p=0;l=0;
   r=0;lid=0;
   esn=0.0; lty=0;
}
//--------------------
// copy tree tree o to tree n
void tree::cp(tree_p n, tree_cp o)
// assume n has no children (so we don't have to kill them)
// recursion down
{
   if (n->l)
   {
      cout << "cp:error node has children\n";
      return;
   }

   n->mu = o->mu;
   n->v = o->v;
   n->c = o->c;
   n->lid = o->lid;
   n->esn = o->esn;
   n->lty = o->lty;

   if (o->l)
   { // if o has children
      n->l = new tree;
      (n->l)->p = n;
      cp(n->l, o->l);
      n->r = new tree;
      (n->r)->p = n;
      cp(n->r, o->r);
   }
}
//--------------------------------------------------
// operators
tree &tree::operator=(const tree &rhs)
{
   if (&rhs != this)
   {
      tonull();       // kill left hand side (this)
      cp(this, &rhs); // copy right hand side to left hand side
   }
   return *this;
}
//--------------------------------------------------
// functions
std::ostream &operator<<(std::ostream &os, const tree &t)
{
   tree::cnpv nds;
   // nds.clear();
   t.getnodes(nds);
   os << nds.size() << std::endl;
   for (unsigned int i = 0; i < nds.size(); i++)
   {
      os << nds[i]->nid() << " ";
      os << nds[i]->getv() << " ";
      os << nds[i]->getc() << " ";
      os << nds[i]->getmu() << " ";
      // os << nds[i]->getlid() << " ";
      // os << nds[i]->getgsw() << " ";
      // os << nds[i]->getesn() << std::endl;
   }
   return os;
}
std::istream &operator>>(std::istream &is, tree &t)
{
   unsigned int tid, pid;                    // tid: id of current node, pid: parent's id
   std::map<unsigned int, tree::tree_p> pts; // pointers to nodes indexed by node id
   unsigned int nn;                          // number of nodes

   t.tonull(); // obliterate old tree (if there)

   // read number of nodes----------
   is >> nn;
   if (!is)
   {
      // cout << ">> error: unable to read number of nodes" << endl;
      return is;
   }

   // read in vector of node information----------
   std::vector<node_info> nv(nn);
   for (unsigned int i = 0; i != nn; i++)
   {
      is >> nv[i].id >> nv[i].v >> nv[i].c >> nv[i].mu >> nv[i].lid >> nv[i].esn >> nv[i].lty;
      // is >> nv[i].id >> nv[i].v >> nv[i].c >> nv[i].lid >> nv[i].gsw >> nv[i].esn;
      if (!is)
      {
         // cout << ">> error: unable to read node info, on node  " << i+1 << endl;
         return is;
      }
   }
   // first node has to be the top one
   pts[1] = &t; // careful! this is not the first pts, it is pointer of id 1.
   t.setv(nv[0].v);
   t.setc(nv[0].c);
   t.setmu(nv[0].mu);
   t.setlid(nv[0].lid);
   t.setesn(nv[0].esn);
   t.setlty(nv[0].lty);
   t.p = 0;

   // now loop through the rest of the nodes knowing parent is already there.
   for (unsigned int i = 1; i != nv.size(); i++)
   {
      tree::tree_p np = new tree;
      np->v = nv[i].v;
      np->c = nv[i].c;
      np->mu = nv[i].mu;
      np->lid = nv[i].lid;
      np->esn = nv[i].esn;
      np->lty = nv[i].lty;
      tid = nv[i].id;
      pts[tid] = np;
      pid = tid / 2;
      // set pointers
      if (tid % 2 == 0)
      { // left child has even id
         pts[pid]->l = np;
      }
      else
      {
         pts[pid]->r = np;
      }
      np->p = pts[pid];
   }
   return is;
}
//--------------------
// add children to bot node *np
void tree::birthp(tree_p np, unsigned int v, unsigned int c, double esn, unsigned int lidr, unsigned int ltyl, unsigned int ltyr)
{
   tree_p l = new tree;
   tree_p r = new tree;
   np->l = l;
   np->r = r;
   r->lid = lidr;
   unsigned int lidl = np->lid;
   l->lid = lidl;
   l->lty = ltyl;
   r->lty = ltyr;
   np->v = v;
   np->c = c;
   np->esn = esn;
   np->lid = 0;
   np->lty = 0;
   l->p = np;
   r->p = np;
}

//--------------------
// kill children of  nog node *nb
void tree::deathp(tree_p nb)
{
   unsigned int lidl = (nb->l)->getlid();
   nb->lid = lidl;
   delete nb->l;
   delete nb->r;
   nb->l = 0;
   nb->r = 0;
   nb->v = 0;
   nb->c = 0;
   nb->esn = 0;
   nb->mu = 0;
   nb->lty = 0;
}

void tree::varcount(std::vector<unsigned int>& vcnt){
   unsigned int var  = this->getv();
   if(l){
      vcnt[var] += 1;
      l->varcount(vcnt);
      r->varcount(vcnt);
   }
}

void tree::getprior(std::vector<double> &tree_lprlik, const std::vector<double> &alpha_vec, const double &beta){
   unsigned int depth = this->depth(); unsigned int len = alpha_vec.size();
   if(l){
      for(unsigned int i=0; i < len; ++i){
         tree_lprlik[i] += std::log(alpha_vec[i] / std::pow((double) (1+depth), beta));
      }
      l->getprior(tree_lprlik, alpha_vec, beta);
      r->getprior(tree_lprlik, alpha_vec, beta);
   }else{
      if(this->getlty()==1){
         for(unsigned int i=0; i < len; ++i){
            tree_lprlik[i] += std::log(1 - alpha_vec[i] / std::pow((double) (1+depth), beta));
         }
      }
   }
}


bool tree::ismergeable(){
   if(this->mtype() == 'n'){
      return true;
   }
   else{return false;}
}


/*
bool tree::ismergeable(){
   if((this->ntype()=='n')){
     return true;
   }else{
     return false;
   }
}
*/

/*
void tree::getrules(arma::uvec& esnvec, arma::vec& gswvec, unsigned int& node_id){
   if(l){
      unsigned int esn  = this->getesn(); double gsw = this->getgsw(); 
      esnvec(node_id) = esn; 
      gswvec(node_id) = gsw;
      node_id += 1;
      l->getrules(esnvec, gswvec, node_id);
      r->getrules(esnvec, gswvec, node_id);
   }
}
*/


/*
unsigned int tree::getbadcut(unsigned int v){
  tree_p par=this->getp();
  if(par->getv()==v)
    return par->getc();
  else
    return par->getbadcut(v);
}

#ifndef NoRcpp
// instead of returning y.test, let's return trees
// this conveniently avoids the need for x.test
// loosely based on pr()
// create an efficient list from a single tree
// tree2list calls itself recursively

Rcpp::List tree::tree2list(xinfo& xi, double center, double scale) {
  Rcpp::List res;

  // five possible scenarios
  if(l) { // tree has branches
    //double cut=xi[v][c];
    unsigned int var=v, cut=c;

    var++; cut++; // increment from 0-based (C) to 1-based (R) array index

    if(l->l && r->l)         // two sub-trees
      res=Rcpp::List::create(Rcpp::Named("var")=(int)var,
              //Rcpp::Named("cut")=cut,
              Rcpp::Named("cut")=(int)cut,
              Rcpp::Named("type")=1,
              Rcpp::Named("left")= l->tree2list(xi, center, scale),
              Rcpp::Named("right")=r->tree2list(xi, center, scale));
    else if(l->l && !(r->l)) // left sub-tree and right terminal
      res=Rcpp::List::create(Rcpp::Named("var")=(int)var,
              //Rcpp::Named("cut")=cut,
              Rcpp::Named("cut")=(int)cut,
              Rcpp::Named("type")=2,
              Rcpp::Named("left")= l->tree2list(xi, center, scale),
              Rcpp::Named("right")=r->gettheta()*scale+center);
    else if(!(l->l) && r->l) // left terminal and right sub-tree
      res=Rcpp::List::create(Rcpp::Named("var")=(int)var,
              //Rcpp::Named("cut")=cut,
              Rcpp::Named("cut")=(int)cut,
              Rcpp::Named("type")=3,
              Rcpp::Named("left")= l->gettheta()*scale+center,
              Rcpp::Named("right")=r->tree2list(xi, center, scale));
    else                     // no sub-trees
      res=Rcpp::List::create(Rcpp::Named("var")=(int)var,
              //Rcpp::Named("cut")=cut,
              Rcpp::Named("cut")=(int)cut,
              Rcpp::Named("type")=0,
              Rcpp::Named("left")= l->gettheta()*scale+center,
              Rcpp::Named("right")=r->gettheta()*scale+center);
  }
  else // no branches
    res=Rcpp::List::create(Rcpp::Named("var")=0, // var=0 means root
            //Rcpp::Named("cut")=0.,
            Rcpp::Named("cut")=0,
            Rcpp::Named("type")=0,
            Rcpp::Named("left") =theta*scale+center,
            Rcpp::Named("right")=theta*scale+center);

  return res;
}

// for one tree, count the number of branches for each variable
Rcpp::IntegerVector tree::tree2count(unsigned int nvar) {
  Rcpp::IntegerVector res(nvar);

  if(l) { // tree branches
    res[v]++;

    if(l->l) res+=l->tree2count(nvar); // if left sub-tree
    if(r->l) res+=r->tree2count(nvar); // if right sub-tree
  } // else no branches and nothing to do

  return res;
}
#endif

*/
