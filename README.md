Feature-based Neural Estimation for Tempered Fractional Brownian Motion
This repository has the code for the neural network estimation paper, which is used to figure out the Hurst parameter $H$ and the tempering parameter $\lambda$ from a single set of regular data points from a tempered fractional Brownian motion, either Type I (TFBM-I) or Type II (TFBM-II).

The approach involves using a distinct neural network for each type of process. These networks rely on the same set of features - 52 multiscale trajectory features - to make predictions about $H$ and $\log \lambda$. A simulation study was conducted to compare the performance of the neural estimator, referred to as NN, with two other methods: exact Gaussian maximum likelihood, or MLE, and debiased Whittle estimation, known as dWhittle. This comparison looked at how accurately each method could estimate parameters and how quickly a trained network could do this for a new trajectory.

Project files
File	Purpose
tfbm_estimation_v2.py	This script is used for training neural networks, making predictions, and evaluating them with Monte Carlo methods.
tfbm.zip	This is the code for TFBM-I and TFBM-II simulations, it's version 2.0-oct2026.
benchmarks.zip	This file has scripts and tools to help with benchmark tests for exact MLE and dWhittle.
Getting started
This project used Python 3.10 and some other tools like NumPy, SciPy, mpmath, pandas, PyTorch, and threadpoolctl. To get the exact likelihood benchmarks, they also needed something called Numba.

To get started, unpack the simulator files so the tfbm/ folder is right next to the tfbm_estimation_v2.py file. Then, from the main directory, you can run the command that matches the type of process you want to train, it's pretty straightforward.

python tfbm_estimation_v2.py --type 1 --results-root ./submission_runs
python tfbm_estimation_v2.py --type 2 --results-root ./submission_runs
To get started, use the --results-root option to choose where you want your output to go. Next, unzip the benchmarks.zip file to find the scripts that let you compare things.

Simulation design
The study looks at paths that are simulated, with 4,096 points and 4,095 small steps in between. It uses four different Hurst values: 0.15, 0.35, 0.65, and 0.85. There are also four shared tempering values: 0.001, 0.01, 0.1, and 1.0. For the Type I study, they added two more tempering values, 0.3 and 0.6. This gives us a total of 24 different settings for Type I and 16 settings for Type II.

We tested three estimators on the same routes in each scenario. Each Type I scenario had 5,000 routes and each Type II scenario had 1,000 routes. For Type II, we compared pairs using the first 1,000 predictions from the original 5,000 predictions for each scenario. We also looked at the raw trajectory fingerprints before preprocessing to make sure the routes were aligned.

The study looks at how accurate its predictions are, using things like bias and a measure of error called RMSE, for a few key values: $H$, $\lambda$, and $\log \lambda$. It treats each simulation setting the same, so they all count equally. To understand how reliable the results are, it calculates the standard errors from the Monte Carlo simulations. When comparing the errors of different methods, it uses the fact that they're all based on the same underlying paths, which helps account for how the methods are related to each other.

Reported training runs
We used the same master seed, 1234, for both runs. The $\log \lambda$ values were picked randomly between $\log(0.001)$ and $\log(1.5)$.

Process	Batch size	Paths for calibration	Validation file paths	Number of epochs done	Chosen epoch
TFBM-I	64	8,192	13,107	36	26
TFBM-II	has 16 items	with 8,192 in total	and 3,277 are used	it is 50 percent full	and runs at 40 percent capacity
Main findings
TFBM-I estimation accuracy
At a low setting of $\lambda=0.01$ and a moderate setting of $\lambda=0.1$, the average error in estimating the Hurst parameter was very similar for the neural network and the exact MLE method. The neural network had an average error of 0.01254, while the exact MLE method had an average error of 0.01233. This was also true when looking at the original scale of $\lambda$. When compared to the dWhittle method, the neural network performed just as well in estimating the Hurst parameter, but it did a better job of estimating the tempering parameter, with lower errors on both the original and log scales.

At two other tempering values, $\lambda=0.3$ and $\lambda=0.6$, the exact MLE gave the best results for $H$, $\lambda$, and $\log \lambda$ in terms of mean RMSE. This was because it had the lowest error rate.

The manuscript also gives the exact lowest possible error rates for the original 16 Type I settings using Gaussian Cramér–Rao bounds. It shows the square roots of these error rates as a guide for the standard deviations of estimators that are not biased.

TFBM-I computation time
The average time it took to complete each path using one CPU thread was:

Method	Mean time per path
Trained neural network	3.30 ms
Debiased Whittle	0.712 s
Exact Gaussian MLE	1.443 s
The time it takes for the neural network to work includes getting data ready, finding important features, making sure everything is on the same scale using numbers we already know, and making a guess. We don't count the time it takes to train the network when it's not being used or to create fake paths.

TFBM-II tempering bias
When we set $\lambda=1.0$, the neural network had a habit of guessing the tempering parameter too low. This mistake was most noticeable when we used Hurst values close to $1/2$. What's interesting is that at $H=1/2$, TFBM-II is basically the same as Brownian motion, no matter what $\lambda$ we use. So at this specific Hurst parameter, the distribution of the process is always the same, no matter how we temper it.

Maintainer
If you have any questions about the code or how the simulation was set up, just let Prosper Aimé Tchoumo at Iowa State University know by opening a GitHub issue, and they will do their best to help with your concerns or the results that were found.
