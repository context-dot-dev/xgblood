// Local collectives replicate rank-ordered row partitions for the CPU trainer.
// Retain the original matrix on its owner so predictions remain partition-local.
namespace {
namespace distributed {
thread_local U session = 0, step = 0;

void broadcast(void* data, size_t bytes, int root) {
  if (XGCommunicatorBroadcast(data, bytes, root)) throw std::runtime_error(error);
}

template <class T>
void receive(vector<T>& out, T const* local, U count, int root) {
  if (!count) return;
  const auto bytes = mul(count, sizeof(T));
  out.resize(count);
  if (XGCommunicatorGetRank() == root) std::memcpy(out.data(), local, bytes);
#ifdef XGBLOOD_NCCL
  if (xgb_nccl::group.comm) return xgb_nccl::group.send(out.data(), bytes, root);
#endif
  broadcast(out.data(), bytes, root);
}

// Rows from different workers may use different categorical codes for the
// same value. Build one dictionary per column before invoking Blood's recoder.
void merge_categories(Matrix& dst, Matrix const& src) {
  require(dst.dictionaries.size() == src.dictionaries.size(), "Inconsistent categorical features");
  for (auto const& item : src.dictionaries) {
    auto& target = dst.dictionaries.at(item.first);
    auto const& incoming = item.second;
    if (incoming == target) continue;
    require(target.type == incoming.type, "Inconsistent category types between workers");
    U width = target.type.empty() ? 0 : target.type.at(2) - '0';
    Dictionary merged;
    merged.type = target.type;
    merged.values.resize(target.values.size() + incoming.values.size());
    merged.offsets.resize(target.offsets.size() + incoming.offsets.size());
    U sizes[2]{};
    require(xgn_merge_categories(SLICE(target.values), SLICE(target.offsets), SLICE(incoming.values),
                                 SLICE(incoming.offsets), width, SLICE(merged.values),
                                 SLICE(merged.offsets), sizes, 2), "Invalid distributed dictionary");
    merged.values.resize(sizes[0]);
    merged.offsets.resize(sizes[1]);
    target = std::move(merged);
  }
}

using Shape = xgblood_ShardShape;

std::shared_ptr<Matrix> gather(Matrix const& local, F* grad, F* hess) {
  int world = XGCommunicatorGetWorldSize(), rank = XGCommunicatorGetRank();
  auto dst = std::make_shared<Matrix>();
  vector<Shape> parts(world);
  vector<Matrix> shards(world);
  string info = matrix_metadata(local);
  U total = 0, targets = 0;
  for (int i = 0; i < world; ++i) {
    auto& p = parts[i];
    if (i == rank)
      p = {local.rows,
           local.cols,
           local.labels.size(),
           local.weights.size(),
           local.initial.size(),
           local.lower.size(),
           local.upper.size(),
           local.feature_weights.size(),
           local.group_ptr.size(),
           local.quantile,
           local.cut_bins,
           info.size(),
           grad ? grad->size() : 0,
           hess ? hess->size() : 0};
    broadcast(&p, sizeof(p), i);
    if (!p.rows) continue;
    switch (xgn_shard_shape(&p, total, targets, grad != nullptr)) {
      case 1: break;
      case -2: throw std::invalid_argument("Invalid distributed metadata");
      case -3: throw std::invalid_argument("Inconsistent distributed metadata dimensions");
      case -4: throw std::invalid_argument("Inconsistent distributed derivatives");
      case -5: throw std::invalid_argument("Inconsistent number of targets across workers.");
      default: throw std::invalid_argument("Invalid distributed matrix shape");
    }
    if (!total) targets = p.label / p.rows;
    auto& shard = shards[i];
    shard.cols = p.cols;
    shard.rows = p.rows;
    string encoded = i == rank ? info : string(p.metadata, 0);
    broadcast(encoded.data(), p.metadata, i);
    decode_matrix_metadata(encoded, shard);
    if (!total) {
      dst->cols = shard.cols;
      dst->features = shard.features;
      dst->dictionaries = shard.dictionaries;
      dst->quantile = p.quantile;
      dst->cut_bins = p.bins;
    } else {
      require(dst->cols == shard.cols && dst->features == shard.features &&
                  dst->quantile == p.quantile && (!p.quantile || dst->cut_bins == p.bins),
              "Inconsistent feature schema between workers");
      merge_categories(*dst, shard);
    }
    total += p.rows;
  }
  require(total, "Distributed matrix has no rows");
  dst->values.reserve(mul(total, dst->cols));
  F gradients, hessians;
  for (int i = 0; i < world; ++i) {
    auto& shard = shards[i];
    auto const& p = parts[i];
    if (!p.rows) continue;
    U count = mul(p.rows, p.cols);
    receive(shard.values, local.data(), count, i);
    receive(shard.labels, local.labels.data(), p.label, i);
    receive(shard.weights, local.weights.data(), p.weight, i);
    receive(shard.initial, local.initial.data(), p.margin, i);
    receive(shard.lower, local.lower.data(), p.lower, i);
    receive(shard.upper, local.upper.data(), p.upper, i);
    receive(shard.feature_weights, local.feature_weights.data(), p.features, i);
    receive(shard.group_ptr, local.group_ptr.data(), p.groups, i);
    if (grad) {
      require(!dst->rows || gradients.size() / dst->rows == p.gradient / p.rows,
              "Inconsistent gradient width");
      F values;
      receive(values, grad->data(), p.gradient, i);
      gradients.insert(gradients.end(), values.begin(), values.end());
      receive(values, hess->data(), p.hessian, i);
      hessians.insert(hessians.end(), values.begin(), values.end());
    }
    if (!dst->rows) dst->feature_weights = shard.feature_weights;
    require(dst->feature_weights == shard.feature_weights,
            "Inconsistent feature weights between workers");
    F scratch;
    auto data = category_data(shard, dst->dictionaries, scratch);
    dst->values.insert(dst->values.end(), data, data + count);
    append_batch_metadata(*dst, shard, dst->rows);
    dst->rows += p.rows;
    F().swap(shard.values);
  }
  if (grad) {
    gradients.swap(*grad);
    hessians.swap(*hess);
  }
  return dst;
}
}  // namespace distributed

std::shared_ptr<Matrix> training_matrix(void* handle, F* grad = nullptr, F* hess = nullptr) {
  auto m = lookup<Matrix>(handle);
  require(bool(grad) == bool(hess));
  if (XGCommunicatorGetWorldSize() <= 1) return m;
  if (grad) return distributed::gather(*m, grad, hess);
  // Reuse the same training matrix and histogram index across rounds. A local
  // cache hit is valid only if every rank reused the same collective result.
  U step = m->gathered && m->gathered_session == distributed::session ? m->gathered_step : 0;
  uint64_t bounds[] = {step, UINT64_MAX - step};
  if (XGCommunicatorAllreduce(bounds, 2, 11, 0)) throw std::runtime_error(error);
  if (step && bounds[0] == UINT64_MAX - bounds[1]) return m->gathered;
  m->gathered = distributed::gather(*m, nullptr, nullptr);
  m->gathered_session = distributed::session;
  m->gathered_step = ++distributed::step;
  return m->gathered;
}
}  // namespace
