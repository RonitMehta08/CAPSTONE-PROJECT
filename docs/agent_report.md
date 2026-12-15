# Care session replay

## Routing rules in priority order

| Condition | Action |
|---|---|
| Empty or malformed reference | Request a correction without using tools |
| Explicit IDs in any queue, or a delay or compensation follow-up with a saved ID | Call get_order_details once per distinct ID and stop at the first unknown order. After validation, run check_delay_compensation then predict_refund_risk for each |
| Order with a policy term, or a non-delay question routed outside late_delivery | Also search_policy. For delivery delays use P01 first. For other policy questions prioritise the matching section or refuse below the cutoff |
| Waiting for a payment or refund without a delivery issue | Use search_policy without carrying over an unrelated order |
| Earlier-question request | Retrieve the closest prior user turn as MEMORY |
| Fact request or greeting | Use remembered details as MEMORY |
| Other requests | Search the handbook with the raw query, logging the predicted queue. Refuse below the Part D cutoff |

Classification never vetoes an order lookup. Every trace records the rule,
tool, arguments and observation. The score can prompt review but cannot change
the credit. Memory uses the current user message and recent complete messages
up to 150 words. Recall runs before insertion to prevent a self-match.
Rejected inputs remain in the transcript and vector history. They cannot
overwrite verified facts. After a multi-order lookup the last ID is remembered.

## Fresh sessions and validation

The last row adds the whitespace rejection. The unknown order returns
“Order not found” on the only lookup. Malformed IDs never reach that tool.

| request                                         | tools in order                                                   | expected          | response                                                                                                                                                                                                                                                         | match   |
|-------------------------------------------------|------------------------------------------------------------------|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------|
| ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 min / INR 100 | ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]                                                                                                                                           | True    |
| Order ORD000047 arrived late                    | get_order_details, check_delay_compensation, predict_refund_risk | 58 min / INR 50   | ORD000047 shows a delay of 58 minutes. The wallet credit is INR 50. It is added automatically within 24 hours. [P01]                                                                                                                                             | True    |
| ORD000009 reached after a long wait             | get_order_details, check_delay_compensation, predict_refund_risk | 30 min / INR 50   | ORD000009 shows a delay of 30 minutes. The wallet credit is INR 50. It is added automatically within 24 hours. [P01]                                                                                                                                             | True    |
| ORD000001 was a bit late                        | get_order_details, check_delay_compensation, predict_refund_risk | 29 min / INR 0    | ORD000001 shows a delay of 29 minutes. The wallet credit is INR 0. [P01]                                                                                                                                                                                         | True    |
| ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation, predict_refund_risk | 8 min / INR 0     | ORD000002 shows a delay of 8 minutes. The wallet credit is INR 0. [P01]                                                                                                                                                                                          | True    |
| ORD999999 never reached me                      | get_order_details                                                | —                 | Sorry, I could not find ORD999999. Please check the order ID.                                                                                                                                                                                                    | True    |
| Where is ORD00026?                              | none                                                             | —                 | Please use ORD followed by exactly six digits.                                                                                                                                                                                                                   | True    |
| How long does a card refund take?               | search_policy                                                    | —                 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True    |
| (three spaces)                                  | none                                                             | —                 | Please enter a message so I can help.                                                                                                                                                                                                                            | True    |

## One continuous conversation

### Turn 1

**Customer** · Hi, I am Aarav from Pune.

**Care** · Hello Aarav. How can I help with your order? [MEMORY]

- Tools · none
- Buffer · 6 words · older turns dropped · False
- Recall · none

### Turn 2

**Customer** · My order ORD000266 was very late.

**Care** · ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]

- Tools · get_order_details, check_delay_compensation, predict_refund_risk
- Buffer · 22 words · older turns dropped · False
- Recall · turn 1 (0.15235)

### Turn 3

**Customer** · Will I get any compensation for it?

**Care** · ORD000266 shows a delay of 104 minutes. The wallet credit is INR 100. It is added automatically within 24 hours. [P01]

- Tools · get_order_details, check_delay_compensation, predict_refund_risk
- Buffer · 50 words · older turns dropped · False
- Recall · turn 2 (0.11316), turn 1 (0.04514)

### Turn 4

**Customer** · Also what is the refund timeline for UPI?

**Care** · Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

- Tools · search_policy
- Buffer · 79 words · older turns dropped · False
- Recall · turn 2 (0.27070), turn 3 (0.21779)

### Turn 5

**Customer** · Can I use two promo codes next time?

**Care** · Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

- Tools · search_policy
- Buffer · 132 words · older turns dropped · False
- Recall · turn 2 (0.23986), turn 3 (0.15326)

### Turn 6

**Customer** · How do I change my registered mobile number?

**Care** · The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

- Tools · search_policy
- Buffer · 145 words · older turns dropped · True
- Recall · turn 5 (0.22030), turn 2 (0.13473)

### Turn 7

**Customer** · Do Gold members get free delivery?

**Care** · Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

- Tools · search_policy
- Buffer · 136 words · older turns dropped · True
- Recall · turn 2 (0.19212), turn 3 (0.18787)

### Turn 8

**Customer** · The app freezes on the cart page.

**Care** · For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

- Tools · search_policy
- Buffer · 122 words · older turns dropped · True
- Recall · turn 2 (0.18817), turn 7 (0.12961)

### Turn 9

**Customer** · What is the cancellation fee after the restaurant accepts?

**Care** · An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

- Tools · search_policy
- Buffer · 130 words · older turns dropped · True
- Recall · turn 4 (0.32413), turn 7 (0.30651)

### Turn 10

**Customer** · Is Cash on Delivery allowed for a 2500 rupee order?

**Care** · Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

- Tools · search_policy
- Buffer · 141 words · older turns dropped · True
- Recall · turn 7 (0.41997), turn 9 (0.23025)

### Turn 11

**Customer** · Remind me which order I complained about and what is my name?

**Care** · Name: Aarav. City: Pune. Order: ORD000266. [MEMORY]

- Tools · none
- Buffer · 146 words · older turns dropped · True
- Recall · turn 2 (0.49216), turn 3 (0.18800)

### Turn 12

**Customer** · What did I ask earlier about changing my number?

**Care** · On turn 6 you asked “How do I change my registered mobile number?” [MEMORY]

- Tools · none
- Buffer · 121 words · older turns dropped · True
- Recall · turn 6 (0.55521), turn 11 (0.30590)

Turn 3 uses the order ID in key facts to recheck P01. Turn 11 reads those
facts after the introduction has left the buffer. Turn 12 uses vector recall,
with both turn numbers and cosine scores shown above.

## Why one agent?

1. One coordinator enforces validation before any order tool runs.
2. A single session owns the last order, reducing accidental cross-order replies.
3. Each rule is short enough to test against a boundary case.
4. Separate models already handle language and risk scoring.
5. Split the workflow if payments require separate privileges or independent queues.
6. A triage agent would hand a validated ID and category to a payments specialist.
7. That specialist would return a redacted status and policy ID to the care coordinator.
8. Human staff would retain authority over disputes and high-risk decisions.
