'''
First off.
I'd like to say that the entire premise behind this is flawed.
1) there may be many minima in search space, and we may not find the global one.
2) the optimization process is very slow, and we may not have the resources to run it
3) results such as phase margin and unity-gain frequency can be recorded as nAn, which messes up
    optimization as the prior cannot fit to this discontinuous data (such as mapping 
    all invalid points to 0 gain or when we map invalid phase shift to arbitrary values 
    which is what we do here).
'''

import math
import subprocess
import warnings
import torch

from ax.service.ax_client import AxClient, ObjectiveProperties
from ax.modelbridge.dispatch_utils import choose_generation_strategy
from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
from ax.modelbridge.modelbridge_utils import get_pending_observation_features
from ax.modelbridge.registry import ModelRegistryBase, Models
import matplotlib.pyplot as plt

# remove annoying warnings
warnings.filterwarnings(
    "ignore",
    message = "Encountered exception in computing model fit quality: RandomModelBridge does not support prediction.",
    category = UserWarning,
    module = r"ax\.modelbridge\.cross_validation",
)

warnings.filterwarnings(
    "ignore",
    message = r"If using a 2-dim `batch_initial_conditions`.*",
    category = RuntimeWarning,
    module = r"dataclasses",
)

MUL = 1E9               # units in NANO
PHS_MAX = -0.01
PHS_MIN = -90

def db2dec(my_v):
    '''
    self explanatory
    '''
    my_v = float(my_v)
    return 10**(my_v/20)

def fetchValue(out_st, my_v):
    '''
    comb through the output string to find the value of the measure statement 
    with name my_v, and return it as a float.
    '''
    pfx = ".meas "
    l = out_st.strip().split("\n")
    bk = ""
    for i in range(len(l)):
        if (pfx + my_v) in l[i]:
            if l[i].startswith("Warning"):
                return None
            else:
                bk = l[i+1]
                break
    if bk == "":
        return None
    bk = [j.strip() for j in bk.replace("(", " ").replace(")", " ").split(",")]
    return float(bk[0])

def setAnalysisMode(net_st, modestr):
    '''
    legacy was here for debugging but maybe useful in future when we want to switch between different analysis modes,
    like finding bias points etc
    '''
    modestr = modestr.lower()
    modes = ["op", "ac", "tran", "dc"]
    pfx = "."
    net_st_split = net_st.split("\n")
    for i_n in range(len(net_st_split)):
        i = net_st_split[i_n]
        for j in modes:
            if i.startswith(pfx+j) and j != modestr:
                net_st_split[i_n] = "//" + i
    return "\n".join(net_st_split)
    
def readFile(fp):
    z = ""
    with open(fp, "r", encoding="cp1252") as f:
        z = f.read()
    return z

def writeFile(fp, content):
    with open(fp, "w", encoding="cp1252") as f:
        f.write(content)

def appendToResults(fname, t):
    with open (fname, "a") as f:
        f.write(t + " ")


def isValid(raw_data):
    gain = raw_data.get("gain", (None, 0.0))[0]
    phs = raw_data.get("phs", (None, 0.0))[0]
    if gain is None or phs is None:
        return False
    if math.isnan(gain) or math.isnan(phs):
        return False
    return PHS_MIN <= phs <= PHS_MAX

def to_ax_params(params_si, mul):
    out = {}
    for k, v in params_si.items():
        out[k] = float(v) * mul
    return out

    
def setParams(net_st, params):
    paramstr = " ".join([i+"="+str(params[i]) for i in params])
    net_st_split = net_st.split("\n")
    for i_n in range(len(net_st_split)):
        i = net_st_split[i_n]
        if i.startswith(".param"):
                # print(j, modestr, "\n\nAAAGHGUAGUAH")
            net_st_split[i_n] = ".param " + paramstr
    return "\n".join(net_st_split)


FNAME = "ota5_nmos_22n"
STR_NETLIST = "QUX -Netlist {}.qsch".format(FNAME)
STR_SIMULATE = "QSPICE64 -binary {}.cir".format(FNAME)
STR_MEASURE = "QPOST {}.cir -o {}.out".format(FNAME, FNAME)
STR_OUTFILE = "{}.out".format(FNAME)
STR_NETFILE = "{}.cir".format(FNAME)
#print(STR_MEASURE)

# I would like to note that we can probably speed this up by writing the netlist once and then
# just modifying the parameters in place 
subprocess.run(STR_NETLIST.split(" "), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
og_netlist = readFile(STR_NETFILE)

NUM_SOBOL_TRIALS = 100
NUM_BAYES_TRIALS = 50

# p mujch copied from https://ax.dev/docs/0.5.0/tutorials/modular_botax/
gs = GenerationStrategy(
    steps=[
        GenerationStep(
            model=Models.SOBOL,
            num_trials=NUM_SOBOL_TRIALS,  # How many trials should be produced from this generation step
            max_parallelism=1,  # Max parallelism for this step
        ),
        GenerationStep(
            model=Models.BOTORCH_MODULAR,
            num_trials=-1,  # No limitation on how many trials should be produced from this step
            max_parallelism=1,  # Parallelism limit for this step, often lower than for Sobol
            model_kwargs={
                "torch_device": "cuda" if torch.cuda.is_available() else "cpu",
            },
            model_gen_kwargs={
                "num_restarts": 5,  
                "raw_samples": 20,  
            }
        ),
    ]
)

'''
Notes!

Id = 0.5 * k * W/L * (Vgs - Vth)^2 * (1 + lambda * Vds)
use big W for M5/6 to reduce Vgs in curremt mirror
'''
paramlist = [
    {
        "name": "M1_L",
        "type": "range",
        "value_type": "float",
        "bounds": [1E-7, 1E-6],
        "log_scale": True,
    },
    {
        "name": "M3_L",
        "type": "range",
        "value_type": "float",
        "bounds": [1E-7, 1E-6],
        "log_scale": True,
    },
    {
        "name": "M5_L",
        "type": "range",
        "value_type": "float",
        "bounds": [1E-7, 1E-6],
        "log_scale": True,
    },
    {
        "name": "M1_W",
        "type": "range",
        "value_type": "float",
        "bounds": [1E-7, 50E-6],
        "log_scale": True,
    },
    {
        "name": "M3_W",
        "type": "range",
        "value_type": "float",
        "bounds": [1E-7, 50E-6],
        "log_scale": True,
    },
    {
        "name": "M6_W",
        "type": "range",
        "value_type": "float",
        "bounds": [1E-7, 1000E-6],
        "log_scale": True,
    },
    {
        "name": "Vcm",
        "type": "range",
        "value_type": "float",
        "bounds": [0.3, 0.7],
    }
]

for i in paramlist:
    if "value_type" not in i or i["value_type"] == "float":
        t = i["bounds"]
        i["bounds"] = [j * MUL for j in t]

ax_client = AxClient(generation_strategy=gs)
print("client loaded!")

'''
The goal is to optimize the gain of a 5-transistor OTA, 
while keeping the phase shift and unity gain freq (gbw @ unity) within reasonable ranges.
The parameters being optimized are the lengths and widths of the transistors in the circuit, 
as well as a multiplier for the width of M5 to adjust current mirror ratio. Note that
the differential pairs are symmetric.

We just give it some arbitrary goals for constraints. eg, we use phase shift
to set phase margin constraint (0<x<90 degrees)
'''

ax_client.create_experiment(
    name = "transistor_opt",
    parameters = paramlist,
    objectives = {"gain": ObjectiveProperties(minimize = False)},
    outcome_constraints=[f"phs <= {PHS_MAX}", 
                         f"phs >= {PHS_MIN}"],  
)

# seed optimization with known good starting point in SI units (need to convert)
INITIAL_PARAMS_SI = {
    "M1_L": 100e-9,
    "M3_L": 100e-9,
    "M5_L": 100e-9,
    "M1_W": 1e-6,
    "M3_W": 1e-6,
    "M6_W": 100e-6,
    "Vcm": 0.4,
}

def doTrials(params):
    print(params)
    params = params.copy()
    for i in params:
        params[i] = params[i] / MUL
    
    new_netlist = setAnalysisMode(og_netlist, "ac")
    new_netlist = setParams(new_netlist, params)
    writeFile(STR_NETFILE, new_netlist)
    subprocess.run(STR_SIMULATE.split(" "), stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    subprocess.run(STR_MEASURE.split(" "), stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)

    res = readFile(STR_OUTFILE)
    gain = fetchValue(res, "gain")
    gx = fetchValue(res, "gx")
    phs = fetchValue(res, "phs")
    cur = fetchValue(res, "cur")

    # i understand it may be fundamentally fla
    if gain == None or math.isnan(gain): gain = 0
    if gx == None or math.isnan(gx): gx = 0
    if phs == None or math.isnan(phs): phs = -100
    # if cur == None or math.isnan(cur): cur = 
    return {"gain": (gain, 0.0),
             "phs": (phs, 0.0)}

'''
seed_params_ax = to_ax_params(INITIAL_PARAMS_SI, MUL)
seed_trial = ax_client.attach_trial(parameters=seed_params_ax)
seed_data = doTrials(seed_params_ax)
# print(seed_trial_index)
ax_client.complete_trial(trial_index = 0, raw_data = seed_data)
'''
valid_trial_indices = []
valid_gains = []
    
for trial in range(NUM_SOBOL_TRIALS + NUM_BAYES_TRIALS):
    parameterization, trial_index = ax_client.get_next_trial()
    # print(trial_index)

    trial_data = doTrials(parameterization)
    ax_client.complete_trial(trial_index = trial_index, raw_data = trial_data)

    if isValid(trial_data):
        valid_trial_indices.append(trial_index)
        valid_gains.append(trial_data["gain"][0])

    # print("complete")
    if trial_index + 1 > NUM_SOBOL_TRIALS:
        try:
            best_parameters, values = ax_client.get_best_parameters(use_model_predictions=False)
            means, covariances = values
            # log the values
            appendToResults("res.txt", " ".join([str(i) for i in means.values()]) + "\n")
            print(means)
            print(best_parameters)
        except:
            pass

ax_client.save_to_json_file()

best_parameters, values = ax_client.get_best_parameters(use_model_predictions=False)
means, covariances = values
# log the values
appendToResults("res.txt", " ".join([str(i) for i in means.values()]) + "\n")
print(means)
print(best_parameters)

running_max = []
current_max = float("-inf")
for g in valid_gains:
    current_max = max(current_max, g)
    running_max.append(current_max)

plt.figure(figsize = (10, 5))
plt.plot(valid_trial_indices, valid_gains, marker = "o", linewidth = 1.2, label="valid trial gain")
plt.plot(valid_trial_indices, running_max, linewidth = 2.0, label="valid max gain")
plt.xlabel("Trial index")
plt.ylabel("Gain")
plt.title("Gain for Valid Trials")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("valid_trial_gains.png", dpi = 300)
plt.close() 