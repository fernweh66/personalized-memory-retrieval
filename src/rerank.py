"""Training-free reranking. Input: query, user messages, positions and MiniLM cache."""
from collections import Counter
from dataclasses import dataclass
import math
import re
from . import dense

TIME = "Dense + Time"
CONTEXT = "Dense + Context"
OURS = "Ours"
ADDITIVE = "Context + global time"
VARIANTS = (TIME, CONTEXT, OURS, ADDITIVE)
DECAY = 0.35

STOP = set("""i me we my our a an the to of for on from with and or is at in your you
that by it as this these those please help need can could would want have about my
here following how some new create write writing make prepare assist draft develop
using provide has be what which s t am are will like should into based if include
use do all also more below specific notes their them they task work""".split())

def phrases(text):
    # The opening request usually precedes pasted source material.
    words = re.findall(r"[a-z]+", text.casefold())[:48]
    words = [w for w in words if w not in STOP]
    return {tuple(words[i:i+n]) for n in (1,2,3) for i in range(len(words)-n+1)}

def context(query, memories, scale):
    wanted = phrases(query)
    matches = []
    for h in memories:
        initial = next(m["content"] for m in h["messages"] if m["role"]=="user")
        matches.append(wanted & phrases(initial))
    freq = Counter(g for match in matches for g in match)
    def weight(g):
        df = freq[g]
        recurrence = 1.0 if df >= 2 else .2
        return recurrence * len(g)**2 * math.log((len(memories)+1)/(df+1))
    evidence = [math.fsum(weight(g) for g in match) for match in matches]
    context_scores = [1-math.exp(-v/scale) for v in evidence]
    def overlap(i,j):
        shared = math.fsum(weight(g) for g in matches[i] & matches[j])
        return 1-math.exp(-shared/scale)
    balances = [math.fsum((1 if i>j else -1)*overlap(i,j)
                           for j in range(len(matches)) if i!=j)
                for i in range(len(matches))]
    return context_scores,balances

@dataclass(frozen=True)
class Features:
    position: int
    semantic: float
    context: float
    global_time: float
    local_time: float

def features(query, memories, vectors, scale):
    ordered = sorted(memories,key=lambda m:m["position"])
    base = dense.rank(query,ordered,vectors)
    sims = dict(base)
    affinity,balances = context(query,ordered,scale)
    latest = ordered[-1]["position"]
    result = {}
    for i,m in enumerate(ordered):
        j = m["position"]
        # Recent unrelated interactions should not age this query's memories.
        balance = balances[i]
        result[j] = Features(j,sims[j],affinity[i],math.exp(-DECAY*(latest-j)),
                             math.tanh(DECAY*balance))
    # Stable sorting will inherit Dense's deterministic tie break.
    return [result[j] for j,_ in base]

def rank(items, method, alpha, beta):
    if method not in VARIANTS:
        raise ValueError(method)
    if (method==TIME and alpha!=0) or (method==CONTEXT and beta!=0):
        raise ValueError("Ablated feature must have zero weight")
    def score(f):
        time = f.local_time if method==OURS else f.global_time
        return f.semantic + alpha*f.context + beta*time
    return sorted([(f.position,score(f)) for f in items],key=lambda x:-x[1])
