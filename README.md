# OPTIMIZING OTA-5 WITH BO

First off.
I'd like to say that the entire premise behind this is flawed.
1) there may be many minima in search space, and we may not find the global one.
2) the optimization process is very slow, and we may not have the resources to run it
3) results such as phase margin and unity-gain frequency can be recorded as nAn, which messes up
    optimization as the prior cannot fit to this discontinuous data (such as mapping 
    all invalid points to 0 gain or when we map invalid phase shift to arbitrary values 
    which is what we do here).

Settings: constrain phase margin 0 to 90, maximise gain, 100 sobol, 50 bayesian.

![gain chart](valid_trial_gains.png)