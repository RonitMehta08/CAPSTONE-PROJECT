# Local monitoring and score explanation

## Live checks

Every successful POST to /predict-risk contributes a delay and a flag.
Each successful /triage call contributes one predicted queue. GET /health
returns the last complete windows and active alerts. No request text,
order ID or customer ID is stored by the monitor.

| Signal | Training reference | Alert after two consecutive windows |
|---|---:|---|
| 90th percentile of signed delay | 28.00 min | Absolute shift above 10 minutes |
| Share flagged at 0.2 | 27.500% | Absolute shift above 8 percentage points |
| Largest queue share change | 16.667% per queue | Absolute shift above 8 percentage points |

Windows contain 100 calls per endpoint and do not overlap. Alerts clear
on the next normal window. A restart resets all counters. Training references
use 3200 orders and 720 labelled tickets. The live queue check
compares predictions against labelled proportions, so a shift can reflect
traffic or errors. A flag is a prediction. Actual refunds and fairness need
later outcomes. Alerts prompt investigation and never change the weights.

## Replay

The following state comes from replaying the training split in shuffled split
order using risk predictions and true queue labels. This checks the mechanics
and provides no independent performance estimate.

~~~json
{
  "window_size": 100,
  "completed": {
    "risk": 32,
    "triage": 7
  },
  "latest": {
    "delay_p90_min": 30.1,
    "flag_share": 0.28,
    "max_queue_shift": 0.04667
  },
  "alerts": []
}
~~~

## Why ORD000266 enters the review queue

The fitted intercept is -1.785389. Each entry below is a transformed
input times its logistic coefficient. The segment contribution sums all three
one-hot terms after standardisation and shrinkage.

| input             |   change in log odds |
|-------------------|----------------------|
| late_minutes      |             6.324770 |
| restaurant_rating |             0.360578 |
| large_basket      |            -0.106645 |
| segment           |            -0.047226 |

The intercept plus the unrounded terms gives 4.746089 weighted log odds.
Applying the logistic function gives a **0.991389** score, identical to predict_one
within 1e-12. Positive terms raise the score relative to the training centre.
The model gives refund cases double weight. The result ranks orders for review
and may overstate the real refund frequency. The 104-minute delay independently
qualifies for INR 100 under P01.
