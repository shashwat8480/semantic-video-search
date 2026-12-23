# Checkpoint 4: plan and prediction, written before changing the search

**Event order.** Q05, Q22, Q23 and Q24 say "before" or "after". The current system reads the whole sentence as
one description of one picture, so the other event confuses it. Plan: split the sentence into the event we want
and the event it is compared with, search for each, and use their times.
Prediction: Q05 stays right and at least one of Q22, Q23 and Q24 improves. Risk: a wrong split, or finding the
other event at the wrong time, could break a query that works now.

**Bottleneck.** The second model takes nearly all of the time of a query. Plan: measure it, then make one change,
which is to give it smaller pictures.
Prediction: clearly faster, but with some loss on small details such as the sign (Q15) or the backpack (Q06).
