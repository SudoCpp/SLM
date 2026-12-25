/*
 * stacking.c - Progressive stacking: grow the network by copying layers.
 * (part of the stacked GPT program; shared declarations are in sgpt.h)
 *
 * IDEA. Deep nets are expensive to train, but a shallow net learns the coarse structure of
 * the data cheaply. Progressive stacking trains a 2-layer model, grows it to 4, then 8 (the
 * schedule is in main.c), reusing what was learned, so most steps run at a low cost per step.
 * The parameter array is allocated once for the FINAL depth (Config.L); growing only means
 * making more of it active (the `depth` argument of train_steps/forward).
 *
 * HOW THE NEW LAYERS ARE INITIALISED:
 *  - Identity init (model.c, model_init): the output projections attn_proj_weight and mlp_down_weight and all biases
 *    are zero, so a new block computes x + 0 + 0 = x. The network function is exactly
 *    unchanged when the block is switched on, hence the loss does not jump; the block then
 *    learns by gradient (qkv_weight/mlp_up_weight are random, so gradients reach attn_proj_weight/mlp_down_weight and they leave zero).
 *  - Copy init (grow_copy below, Gong et al. 2019): new layers are copies of trained ones. The
 *    function does change (layers are applied twice), but blocks of a residual network only
 *    refine the stream by small additions, so the new function stays close to the old one, the
 *    loss stays low, and the copies start from useful weights instead of noise.
 *  - --freeze-layers (stage option, see main.c/train.c): old layers are not updated while the new
 *    ones train (first_trained_layer = old depth). backward() stops at the first new block, and the
 *    frozen blocks share one scratch activation buffer, saving compute and memory.
 * In every case each stage begins with a fresh Adam state (train_steps zeroes m and v), and
 * trainable_ranges (optimizer.c) lists exactly which parameter ranges that stage updates.
 */
#include "sgpt.h"

/* ------------------------------------------------------------------ stacking */
/* Grow from `old` to `new_` layers by COPY initialisation: layer i (old <= i < new_) becomes an
 * exact copy of layer i - old, all 12 tensors at once (one memcpy, since a layer is contiguous).
 * Valid when i - old is an already trained layer, i.e. new_ <= 2*old.
 * With old=2,new=4: layers 2,3 <- 0,1; with 4 -> 8: layers 4..7 <- 0..3. (Gong et al. 2019,
 * "Efficient training of BERT by progressively stacking": the stacked model repeats the
 * trained layer pattern.) Weights only; the Adam state restarts in train_steps. */
void grow_copy(Model *model, int old_layers, int new_layers)
{
    size_t layer_params = layer_size(&model->config), hidden_dim = (size_t)4 * model->config.embed_dim;
    for (int layer = old_layers; layer < new_layers; layer++) /* a copied layer also copies its activation choices */
        memcpy(model->activation_ids + layer * hidden_dim, model->activation_ids + (layer - old_layers) * hidden_dim, hidden_dim);
    for (int layer = old_layers; layer < new_layers; layer++)
        memcpy(model->weights.layers[layer].attn_norm_gain, model->weights.layers[layer - old_layers].attn_norm_gain, layer_params * sizeof(real));
}
