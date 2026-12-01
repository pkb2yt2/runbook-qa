# Credit balance

BALANCE-01: A negative statement balance can represent a credit owed to the customer. Preserve the signed amount and check the statement before treating it as a data error.

# No outstanding balance

BALANCE-02: When the total positive bill balance is zero, the payment-to-bill ratio is undefined. Mark the ratio as missing. Do not divide by zero or assume the ratio is zero.
