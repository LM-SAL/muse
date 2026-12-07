=========
Changelog
=========

.. note::

    This README was adapted from the pytest changelog readme under the terms of the MIT licence.

This directory contains "news fragments", short **ReST** files that ``towncrier`` adds to the next ``CHANGELOG``.

A fragment is for a change a user of the last release must know of: one that breaks their code or the files they read, a new capability, or different numbers from a standard run.
Most pull requests get none: a fixed figure or message, a documentation change, a faster function, a fix on a path no default takes, or a change to something new since the last release gets the ``No Changelog Entry Needed`` label instead.
Write one or two full sentences for users, with correct case and punctuation, for example::

    Add support for Helioprojective coordinates in `sunpy.coordinates.frames`.

Please try to use Sphinx intersphinx using backticks.

Each file should be named like ``<PULL REQUEST>.<TYPE>[.<COUNTER>].rst``, where ``<PULL REQUEST>`` is a pull request number, ``COUNTER`` is an optional number if a PR needs multiple entries with the same type and ``<TYPE>`` is one of:

* ``breaking``: A change which requires users to change code and is not backwards compatible. (Not to be used for removal of deprecated features.)
* ``feature``: A new capability.
* ``bugfix``: A fix that changes the results of a standard run.
* ``doc``: A new example.
* ``deprecation``: Feature deprecation
* ``removal``: Feature removal.

So for example: ``123.feature.rst``, ``456.bugfix.rst``.

If you are unsure what pull request type to use, don't hesitate to ask in your PR.

``towncrier`` reflows the text, so keep it to one paragraph; ``towncrier build --draft`` previews the release notes.
