# Six care queues

| category              |   tickets |
|-----------------------|-----------|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

## Cleaning and term weights

| original                                                                                                          | clean                                                                                                           |
|-------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| I was promised a refund but nothing has come back to my account, very disappointed!!!                             | i was promised a refund but nothing has come back to my account very disappointed                               |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                               | got paneer instead of chicken wrong item delivered this is urgent                                               |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                                                 | card was charged and the app says payment pending this is urgent                                                |
| order delayed by almost an hour, nobody is updating me, thanks                                                    | order delayed by almost an hour nobody is updating me thanks                                                    |
| MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve |

Lowercase and remove URLs, social tags, order references, punctuation and numbers.
For the sparse models remove English stop words and apply Porter stemming to
merge inflections without downloading a lexical database. It can truncate
useful words. Examples with dictionary lemmas for comparison include delivery → deliveri (lemma delivery), quality → qualiti (lemma quality), unhygienic → unhygien (lemma unhygienic).

| representation   |   vocabulary | shape      |   zero % |
|------------------|--------------|------------|----------|
| CountVectorizer  |          170 | (900, 170) |  96.1255 |
| TfidfVectorizer  |          170 | (900, 170) |  96.1255 |

The full-corpus matrices above describe sparsity only. The supervised pipeline
refits its vectoriser on the training rows alone.

### Manual TF-IDF for the first ticket

Tokens after preprocessing are **promis refund come account disappoint**.

- TF(refund) = 1 / 5 = 0.2000000
- IDF(refund) = ln(900 / 129) = 1.9425824
- Product = 0.3885165

| term       |   manual weight |
|------------|-----------------|
| come       |       0.7167038 |
| promis     |       0.5626821 |
| account    |       0.5225480 |
| disappoint |       0.5079430 |
| refund     |       0.3885165 |

These weights use natural logs with no smoothing or vector normalisation.


## Routing comparison

F1 by queue on the same 180 held-out tickets, with a stratified 80/20 split and seed 42.

| queue                 |   TF-IDF |    MLP |
|-----------------------|----------|--------|
| app_or_account        |   0.9180 | 0.9508 |
| food_quality          |   0.9655 | 0.9831 |
| late_delivery         |   0.9508 | 0.9831 |
| payment_failure       |   0.9677 | 0.9836 |
| refund_status         |   0.9474 | 0.9667 |
| wrong_or_missing_item |   0.9508 | 1.0000 |
| macro avg             |   0.9500 | 0.9779 |

Route with **MLP** for the highest observed macro-F1 (ties favour TF-IDF for latency).
This choice uses the test set as required, so its performance needs independent
confirmation. Template reuse across the split may flatter both systems.

## Does the test set contain familiar wording?

| test slice       |   tickets |   TF-IDF errors |   MLP errors |
|------------------|-----------|-----------------|--------------|
| Seen wording     |       105 |               0 |            0 |
| Unseen wording   |        75 |               9 |            4 |
| Second complaint |        39 |               9 |            4 |
| Single complaint |       141 |               0 |            0 |

The first pair compares lightly cleaned test strings with the training strings.
Different item names can still share a template. The second pair checks for the
generator's extra complaint marker before cleaning. Each pair covers the same
180 tickets. These are reporting slices only and the router receives the full text.

## TF-IDF

| class                 |   precision |   recall |   f1-score |   support |
|-----------------------|-------------|----------|------------|-----------|
| app_or_account        |      0.9032 |   0.9333 |     0.9180 |        30 |
| food_quality          |      1.0000 |   0.9333 |     0.9655 |        30 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |        30 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |        30 |
| refund_status         |      1.0000 |   0.9000 |     0.9474 |        30 |
| wrong_or_missing_item |      0.9355 |   0.9667 |     0.9508 |        30 |
| macro avg             |      0.9519 |   0.9500 |     0.9500 |       180 |

Rows are actual queues and columns are predictions.

| actual                |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|-----------------------|------------------|----------------|-----------------|-------------------|-----------------|-------------------------|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             28 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

## MLP

| class                 |   precision |   recall |   f1-score |   support |
|-----------------------|-------------|----------|------------|-----------|
| app_or_account        |      0.9355 |   0.9667 |     0.9508 |        30 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |        30 |
| late_delivery         |      1.0000 |   0.9667 |     0.9831 |        30 |
| payment_failure       |      0.9677 |   1.0000 |     0.9836 |        30 |
| refund_status         |      0.9667 |   0.9667 |     0.9667 |        30 |
| wrong_or_missing_item |      1.0000 |   1.0000 |     1.0000 |        30 |
| macro avg             |      0.9783 |   0.9778 |     0.9779 |       180 |

Rows are actual queues and columns are predictions.

| actual                |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|-----------------------|------------------|----------------|-----------------|-------------------|-----------------|-------------------------|
| app_or_account        |               29 |              0 |               0 |                 1 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              29 |                       0 |
| wrong_or_missing_item |                0 |              0 |               0 |                 0 |               0 |                      30 |


## Neural training

Frozen all-MiniLM-L6-v2 produces 384 features per lightly cleaned, unstemmed ticket.
A 384 → 96 → 6 network uses ReLU then 25% dropout to discourage dependence on
individual units. Full-batch Adam uses learning rate 0.01 with cross-entropy
on raw logits and integer labels. Evaluation disables dropout and gradients.

|   epoch |     loss |
|---------|----------|
|      10 | 0.587854 |
|      20 | 0.132542 |
|      30 | 0.057750 |
|      40 | 0.027564 |
|      50 | 0.020904 |
|      60 | 0.011395 |
|      70 | 0.010055 |
|      80 | 0.007971 |
|      90 | 0.007195 |
|     100 | 0.007297 |

Loss falls from 0.58785 at epoch 10 to 0.00730 at epoch 100,
showing that the network fits the training examples.
Train macro-F1 1.0000 versus test 0.9779
suggests some overfitting even with regularisation.

## Error review

| ID    | ticket                                                                                                                                                         | true           | wrong predictions                                | likely cause                                                                                             |
|-------|----------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------|--------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| T0514 | `cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice` | refund_status  | MLP → app_or_account / TF-IDF → app_or_account   | The cancellation clause implies a refund without using that word. The later app crash is explicit.       |
| T0646 | `The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!`                  | food_quality   | MLP → refund_status                              | The longer second clause mentions a promised refund and an account, outweighing cold and stale.          |
| T0091 | `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank`                           | late_delivery  | MLP → app_or_account / TF-IDF → app_or_account   | A stuck tracker sounds like an app fault. The blank screen reinforces that reading.                      |
| T0756 | `unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761`                       | app_or_account | MLP → payment_failure / TF-IDF → payment_failure | The address request uses application instead of app. Wallet and payment both point to a competing queue. |
| T0596 | `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!`                    | refund_status  | TF-IDF → wrong_or_missing_item                   | Money has not returned is indirect. Wrong item and forgot the extra side are two strong packing cues.    |
