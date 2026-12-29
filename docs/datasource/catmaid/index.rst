.. _catmaid-datasource:

CATMAID
=======

The CATMAID data service driver exposes skeletons from a CATMAID project,
including spatially indexed skeleton loading and optional editing.

URL syntax
----------

- :file:`catmaid://https://{host}/{project-id}`
- :file:`catmaid://http://{host}/{project-id}`

Browser authentication
----------------------

Neuroglancer first requests CATMAID's anonymous API token so public projects
continue to load without interaction. If the anonymous account cannot access a
project, Neuroglancer asks for a personal CATMAID API token.

Open the CATMAID server, use the account menu to obtain an API token, and paste
it into the Neuroglancer prompt. The browser tab keeps the token under the
CATMAID base URL until the tab closes, so other projects on the same server
reuse it. A rejected token is removed automatically and requested again. Tokens are not
included in datasource URLs or serialized viewer state.

Because an API token has the same permissions as its CATMAID account, use HTTPS
for authenticated deployments and do not share the token.

Python authentication
---------------------

Python-hosted viewers obtain credentials on the Python server. Configure a
token before adding CATMAID layers:

.. code-block:: python

   import neuroglancer

   neuroglancer.set_catmaid_token(
       "https://catmaid.example",
       "your-api-token",
   )

Pass ``None`` as the token to remove a configured value. Deployments may
instead set ``CATMAID_CREDENTIALS`` to a JSON object keyed by CATMAID base
URL:

.. code-block:: shell

   export CATMAID_CREDENTIALS='{"https://catmaid.example": "your-api-token"}'

Tokens configured with ``set_catmaid_token`` take precedence over the
environment. If neither is present, the Python provider attempts anonymous
access.

Server requirements
-------------------

The CATMAID deployment must allow the Neuroglancer origin to make cross-origin
``GET`` and ``POST`` requests and must allow the ``Authorization`` and
``Content-Type`` request headers. Project read and edit access is determined
by the CATMAID account associated with the token.

.. _catmaid-editable-stacks:

Editable stacks
---------------

Neuroglancer opens a project read-only unless an administrator marks its stack
as editable. In the CATMAID admin, open the stack that Neuroglancer reads (the
first project stack whose metadata defines ``spatial`` levels, or else the
first stack) and set ``read_only`` to ``false`` in its metadata:

.. code-block:: json

   {
     "read_only": false
   }

Keep any other metadata keys, such as ``spatial`` and ``cache_provider``. If
``read_only`` is absent, the project stays read-only. A value other than
``true`` or ``false`` also keeps it read-only, and Neuroglancer logs a warning
in the browser console. Reload the Neuroglancer page after changing the
metadata. The CATMAID account still needs edit permission on the project; see
:ref:`skeleton-editing-sources`.

Testing against a real CATMAID
------------------------------

The end-to-end suites start a disposable CATMAID server in Docker and edit it
through the viewer. They need Docker with Docker Compose:

.. code-block:: shell

   npm run test:catmaid:docker

Run them when you change the CATMAID datasource or the skeleton edit queue.
Without Docker the suites are skipped. CI runs them on pull requests that
change that code, and on demand from the workflow's manual run button.
