"""Credible / suspicious source lists (exact domains, no substring matching)."""
from urllib.parse import urlparse

import numpy as np

CREDIBLE_SOURCES = sorted(set([
    # International organizations
    "woah.org", "oie.int", "wahis.woah.org", "fao.org", "empres-i.fao.org",
    "who.int", "codexalimentarius.org",
    # Health / veterinary authorities
    "usda.gov", "aphis.usda.gov", "ars.usda.gov", "cdc.gov", "nih.gov",
    "niaid.nih.gov", "fda.gov", "hhs.gov", "ecdc.europa.eu", "efsa.europa.eu",
    "ema.europa.eu", "eurl.ec.europa.eu", "canada.ca", "inspection.canada.ca",
    "agriculture.gov.au", "mpi.govt.nz", "gov.uk", "apha.gov.uk",
    "anses.fr", "agriculture.gouv.fr", "blv.admin.ch", "bag.admin.ch", "rki.de",
    # Research institutes
    "cirad.fr", "inrae.fr", "pirbright.ac.uk",
    # Veterinary universities
    "vet.cam.ac.uk", "vetmed.ucdavis.edu", "vetmed.tamu.edu", "vetmed.wsu.edu",
    "vet.cornell.edu", "vetmed.illinois.edu",
    # Veterinary societies
    "avma.org", "bva.co.uk", "fve.org", "wsava.org", "waavp.org",
    # Scientific literature
    "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov", "sciencedirect.com",
    "springer.com", "springernature.com", "wiley.com", "academic.oup.com",
    "nature.com", "plos.org", "journals.plos.org", "frontiersin.org", "bmj.com",
    "elsevier.com", "mdpi.com", "vetrecord.com", "avmajournals.avma.org",
    "bvajournals.bmj.com",
    # Media
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "thepigsite.com", "thecattlesite.com", "poultryworld.net", "feedstrategy.com",
]))

SUSPICIOUS_SOURCES = [
    "blogspot.com", "wordpress.com", "medium.com", "substack.com",
    "rumble.com", "t.me", "tiktok.com", "facebook.com",
]


def source_host(source):
    """Extract the hostname of a source (URL or domain)."""
    if source is None or (isinstance(source, float) and np.isnan(source)):
        return ""
    s = str(source).strip().lower()
    if not s:
        return ""
    if "//" not in s:
        s = "//" + s
    host = urlparse(s).hostname or ""
    return host[4:] if host.startswith("www.") else host


def host_matches(host, domain):
    return host == domain or host.endswith("." + domain)
