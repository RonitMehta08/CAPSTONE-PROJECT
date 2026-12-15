# Local monitoring and score explanation

## Live checks

Every successful POST to /predict-risk contributes a delay and a flag.
Each successful /triage call contributes one predicted queue. GET /health
returns the last complete windows and active alerts. No request text,
order ID or customer ID is stored by the monitor.

| Signal | Training reference | Alert after two consecutive windows |
|---|---:|---|
| 90th percentile of signed delay | 28.00 min | Absolute shift above 10 minutes |
| Share flagged at 0.2 | 11.469% | Absolute shift above 8 percentage points |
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
    "flag_share": 0.13,
    "max_queue_shift": 0.04667
  },
  "alerts": []
}
~~~

## Why ORD000266 enters the review queue

The fitted intercept is -2.422525. Each entry below is a standardised
input times its logistic coefficient. Payment and segment contributions sum
all their one-hot terms.

| input                |   change in log odds |
|----------------------|----------------------|
| delay_min            |             5.923008 |
| restaurant_rating    |             0.347034 |
| items_count          |            -0.152770 |
| payment_mode         |            -0.149606 |
| customer_tenure_days |            -0.080493 |
| segment              |            -0.035748 |

The intercept plus the unrounded terms gives 3.428900 log odds.
Applying the logistic function gives **96.8596%**, identical to predict_one
within 1e-12. Positive terms increase estimated risk relative to the training
centre. These are model associations. The 104-minute delay independently
qualifies for INR 100 under P01.
