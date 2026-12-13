"""Use the study's own modules even when a frozen engine checkout is on sys.path.

Some studies place a different checkout first on sys.path to reproduce its
pipeline, measurement and transforms code. Keeping this a regular package
prevents that checkout from silently supplying older research_protocol modules.
"""
