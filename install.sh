#!/bin/bash
set -e

echo "══════════════════════════════════════════════════"
echo "  Step 1/4: Core packages (requirements.txt)"
echo "══════════════════════════════════════════════════"
pip install -r requirements.txt

echo ""
echo "══════════════════════════════════════════════════"
echo "  Step 2/4: Packages needing numpy at build time"
echo "══════════════════════════════════════════════════"
pip install pc-skeletor>=0.0.6 --no-build-isolation
pip install git+https://github.com/meyerls/mistree.git --no-build-isolation

echo ""
echo "══════════════════════════════════════════════════"
echo "  Step 3/4: Packages needing torch at build time"
echo "══════════════════════════════════════════════════"
pip install flash-attn --no-build-isolation
pip install git+https://github.com/octree-nn/ocnn-pytorch.git

echo ""
echo "══════════════════════════════════════════════════"
echo "  Step 4/4: Pointcept local CUDA ops"
echo "══════════════════════════════════════════════════"
POINTCEPT_DIR="${POINTCEPT_DIR:-../Pointcept}"
if [ -d "$POINTCEPT_DIR/libs/pointops" ]; then
    pip install "$POINTCEPT_DIR/libs/pointops"
    pip install "$POINTCEPT_DIR/libs/pointgroup_ops"
else
    echo "⚠ Pointcept not found at $POINTCEPT_DIR"
    echo "  Set POINTCEPT_DIR and re-run, or install manually:"
    echo "    pip install ./libs/pointops ./libs/pointgroup_ops"
fi

echo ""
echo "✅ Done!"