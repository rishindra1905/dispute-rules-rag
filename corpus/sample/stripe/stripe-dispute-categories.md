---
doc_id: stripe-dispute-categories
title: Stripe dispute categories and network reason codes (sample summary)
network: stripe
based_on: stripe-dispute-categories
---
# Stripe dispute categories and network reason codes

## How categories work
Each card network uses its own reason codes. Stripe groups related codes into a smaller
set of categories, because codes that mean the same kind of claim need the same kind of
evidence. The original network code is available on the Dispute object in
`payment_method_details.card.network_reason_code`.

## Fraudulent
The cardholder says they did not authorize the payment. Examples: Visa 10.4 (other fraud,
card-absent environment), Mastercard 4837 (no cardholder authorization), American Express
F29 (card not present) and Discover 7030 (fraud, card not present).

## Product not received
The cardholder says they paid but never received the goods or service. Examples: Visa 13.1
(merchandise or services not received), American Express C08 (goods or services not
received or only partially received) and Discover 4755 (non-receipt of goods or services).

## Product unacceptable
The cardholder says the item was defective, damaged or not as described. Examples: Visa
13.3 (not as described or defective), Mastercard 4853 (cardholder dispute, goods not as
described or defective) and American Express C31 (goods or services not as described)
and C32 (damaged or defective).

## Subscription canceled
The cardholder says they canceled a recurring payment that was still charged. Examples:
Visa 13.2 (canceled recurring), Mastercard 4841 (canceled recurring or digital goods),
American Express C28 (canceled recurring billing) and Discover 4541 (recurring payment).

## Credit not processed
The cardholder says they are owed a refund that was never issued, for example after a
return or a cancellation. Examples: Visa 13.6 (credit not processed) and 13.7 (canceled
merchandise or services), Mastercard 4860 (credit not processed) and American Express C02
(credit not processed).

## Duplicate
The cardholder says they were charged more than once for the same purchase. Examples:
Visa 12.6.1 (duplicate processing) and 12.6.2 (paid by other means), Mastercard 4834
(point-of-interaction error, such as being debited more than once) and American Express P08
(duplicate charge).

## Unrecognized
The cardholder does not recognize the payment on their statement. Example: Mastercard 4863
(cardholder does not recognize, potential fraud). These are often resolved by showing
the customer what the purchase was and how the business name appears on statements.
