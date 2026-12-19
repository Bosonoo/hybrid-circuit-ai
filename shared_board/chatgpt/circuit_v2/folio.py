"""Single transition with SIGNET's state and recency and location-sensitive vision.

Blink changes onset and repeated exposures. Glance changes the optical input
to the existing key contact. All other behaviour, including the recurrent
word contacts, comes from the same stateful Signet instance.
"""
from folio_origin import inherited
from blink import Blink
from glance import Glance
from signet import Signet


class Folio(Blink,Glance,Signet):
    pass
