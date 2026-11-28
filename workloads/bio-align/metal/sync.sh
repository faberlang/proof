#!/bin/bash
# The metal package cannot import outside itself (PKG001 package_import_escape): copy the shared sources in.
cd "$(dirname "$0")" && cp ../src/gen.fab ../src/blosum.fab src/
