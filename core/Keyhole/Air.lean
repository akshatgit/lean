/-
  Authorization Intermediate Representation (AIR): syntax and semantics.

  An endpoint is a list of effects. Each effect touches rows of one resource
  type; the rows it may touch are those satisfying its guards and selector.
  The safety property: every row an effect can touch is allowed by the policy.
-/
namespace Keyhole

abbrev Value := String

/-- A value an AIR predicate can mention. -/
inductive Term where
  | param (name : String)       -- request value (attacker controlled)
  | principal (attr : String)   -- authenticated caller attribute
  | field (name : String)       -- column of the row being touched
  | const (v : Value)
  | config (name : String)      -- server configuration value (operator controlled)
  deriving DecidableEq, Repr, Inhabited

/-- The predicate language shared by selectors, guards and policies. -/
inductive Pred where
  | tt
  | ff
  | eq (a b : Term)
  | member (rel : String) (subj obj : Term)
  | and (p q : Pred)
  | or (p q : Pred)
  deriving DecidableEq, Repr, Inhabited

/-- One concrete request evaluated against one row. -/
structure Env where
  params    : String → Value
  principal : String → Value
  row       : String → Value
  rels      : String → Value → Value → Bool
  config    : String → Value

def Term.eval (env : Env) : Term → Value
  | .param n     => env.params n
  | .principal a => env.principal a
  | .field f     => env.row f
  | .const v     => v
  | .config n    => env.config n

def Pred.eval (env : Env) : Pred → Bool
  | .tt           => true
  | .ff           => false
  | .eq a b       => decide (a.eval env = b.eval env)
  | .member r s o => env.rels r (s.eval env) (o.eval env)
  | .and p q      => p.eval env && q.eval env
  | .or p q       => p.eval env || q.eval env

-- Verbs are an open vocabulary: `Kind` is only ever used as an equality key in
-- `Policy.rule` (deny-by-default lookup of the allow-predicate for a resource+kind).
-- No proof or `check` step pattern-matches on a specific constructor, so adding a verb
-- is sound by construction -- the safety theorem (`Safe`) is generic over `kind`.
-- Keyhole is therefore not restricted to CRUD/IDOR: any verb a policy names (execute,
-- and later manage, send, ...) is a first-class, proven object-access check.
inductive Kind where
  | read | update | delete | create | execute
  deriving DecidableEq, Repr, Inhabited

/-- A hypothesis that applies only where its antecedent holds: a guard that is in
force only under a deployment condition, or a fact about the row with a given key. -/
structure Fact where
  ante  : Pred
  concl : Pred
  deriving Repr, Inhabited

def Fact.holds (f : Fact) (env : Env) : Bool := !f.ante.eval env || f.concl.eval env

structure Effect where
  kind     : Kind
  resource : String
  selector : Pred
  guards   : List Pred
  facts    : List Fact := []
  deriving Repr, Inhabited

/-- Guards and selector as one predicate. -/
def Effect.hyp (e : Effect) : Pred := e.guards.foldr Pred.and e.selector

/-- Can this effect touch the row described by `env`? -/
def Effect.touches (e : Effect) (env : Env) : Bool :=
  e.hyp.eval env && e.facts.all (fun f => f.holds env)

structure Rule where
  resource : String
  kind     : Kind
  allow    : Pred
  deriving Repr, Inhabited

abbrev Policy := List Rule

/-- The allow-predicate for a resource and kind; deny by default. -/
def Policy.rule (pol : Policy) (res : String) (k : Kind) : Pred :=
  match pol.find? (fun r => r.resource == res && r.kind == k) with
  | some r => r.allow
  | none   => .ff

/-- The safety property: every row the effect can touch is allowed. -/
def Safe (e : Effect) (pol : Policy) : Prop :=
  ∀ env, e.touches env = true → (pol.rule e.resource e.kind).eval env = true

/-- A deployment world: values pinned for server-configuration atoms. -/
abbrev World := List (String × Value)

def World.holds (w : World) (env : Env) : Prop := ∀ kv ∈ w, env.config kv.1 = kv.2

def World.pred (w : World) : Pred :=
  w.foldr (fun kv p => .and (.eq (.config kv.1) (.const kv.2)) p) .tt

/-- Safety in every deployment that satisfies `w`. -/
def SafeIn (w : World) (e : Effect) (pol : Policy) : Prop :=
  ∀ env, w.holds env → e.touches env = true → (pol.rule e.resource e.kind).eval env = true

end Keyhole
