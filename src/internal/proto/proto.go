// Package proto defines every message exchanged between components. It is the
// shared contract frozen at task 1.0; change it only with both partners' review.
//
// Conventions (docs/implementation-plan.md §2.1):
//   - Token indices (Idx) are 1-based. All acks are cumulative.
//   - Tokens are GPT-2 token IDs (or mock IDs) as int32; text never crosses the wire.
//   - ReqID is chosen by the caller of Generate; StreamID is chosen by the client
//     library, one per Generate call, and identifies one reader of a request (§2.5).
//   - Epochs start at 1 for a request's first assignment and increase by 1 on each
//     reassignment.
package proto

// MsgType is the one-byte type tag carried in every wire frame.
type MsgType uint8

const (
	TGenerate MsgType = iota + 1
	TDeliver
	TClientAck
	TReject
	THeartbeat
	TAssign
	TToken
	TAck
	TFence
	TCheckpointed
	TPut
	TPutResp
	TGet
	TGetResp
	TCancel
)

// Message is implemented by every message struct.
type Message interface {
	Type() MsgType
}

// ---- client <-> router ----

// Generate asks the router to run (or keep running) a request and to stream its
// tokens to this connection. Idempotent on ReqID: there is exactly one generation per
// ReqID. Each distinct StreamID is a separate reader with its own cursor. A resent
// Generate with a known StreamID (after a reconnect) moves that reader to the new
// connection and restarts its replay from Have+1.
type Generate struct {
	ReqID     string
	StreamID  string
	Prompt    []int32 // non-empty
	MaxTokens int32   // n >= 1
	Have      int32   // last idx this stream already handed to the application (0 = none)
}

// Deliver carries one committed token to one reader. The router retransmits it until
// that reader's ClientAck covers Idx. Final is set on the last token: the EOS token,
// or token MaxTokens.
//
// A Generate whose Have already covers a finished request gets the Final token
// once more. A Final Deliver at or below a stream's cursor carries no new token: it
// tells the client the stream is complete.
type Deliver struct {
	ReqID    string
	StreamID string
	Idx      int32
	Tok      int32
	Final    bool
}

// ClientAck says the stream has received every token up to and including Idx. It is
// only a retransmission hint for the router (§2.5 rule 2).
type ClientAck struct {
	ReqID    string
	StreamID string
	Idx      int32
}

// Cancel says the stream is gone (the application closed it, or it finished and a
// stray Deliver arrived). The router drops that reader and stops sending to it. The
// generation itself continues. It is not acknowledged: if it is lost, the next
// Deliver for the unknown stream triggers another one.
type Cancel struct {
	ReqID    string
	StreamID string
}

// RejectCode says why a Generate was refused.
type RejectCode uint8

const (
	RejectParamMismatch  RejectCode = iota + 1 // known ReqID, different prompt or MaxTokens
	RejectContextTooLong                       // len(Prompt)+MaxTokens exceeds the model context
	RejectBadRequest                           // empty prompt, MaxTokens < 1, empty IDs
)

// Reject refuses a Generate. It is terminal for that stream.
type Reject struct {
	ReqID    string
	StreamID string
	Code     RejectCode
	Detail   string
}

// ---- worker <-> router ----

// ActiveReq is one (request, epoch) a worker is currently running.
type ActiveReq struct {
	ReqID string
	Epoch uint64
}

// Heartbeat is sent by the worker every Timing.HeartbeatInterval. It also registers the
// worker: the router learns about a worker from its first Heartbeat, so a dropped
// first message costs nothing. A Heartbeat with a higher Incarnation for a known
// WorkerID means the old process crashed. The router immediately fails over the old
// incarnation's requests. Active doubles as the Assign ack and lets the router fence
// stale work.
//
// Incarnation must strictly increase across restarts of the same WorkerID (use the
// process start time in Unix nanoseconds). Then a delayed Heartbeat from a dead old
// process (lower Incarnation) is recognized as stale and cannot be mistaken for a
// restart of the live one.
type Heartbeat struct {
	WorkerID    string
	Incarnation uint64 // process start time in Unix nanoseconds
	Slots       int32  // S: max concurrent requests (§3 item 15)
	Active      []ActiveReq
}

// Assign gives a request to a worker under a new epoch. The worker's context is
// Prompt ‖ Committed, and its next token index is len(Committed)+1. The router
// retransmits it until (ReqID, Epoch) shows up in a Heartbeat or a Token for it
// arrives. If the worker already runs ReqID under an older epoch, it drops that
// session and starts this one.
type Assign struct {
	ReqID     string
	Epoch     uint64
	Prompt    []int32
	Committed []int32
	MaxTokens int32
}

// Token is one generated token. The worker retransmits it until an Ack covers Idx. A
// worker runs at most Window tokens past the last Ack.
type Token struct {
	ReqID string
	Epoch uint64
	Idx   int32
	Tok   int32
	Final bool
}

// Ack cumulatively acknowledges tokens up to Idx for (ReqID, Epoch).
type Ack struct {
	ReqID string
	Epoch uint64
	Idx   int32
}

// Fence tells a worker to stop all work on ReqID under any epoch < Epoch: drop the
// session, its retransmit buffer and any pending checkpoint, and free the slot. The
// router sends Fence{current} to the holder of an older epoch after a reassignment,
// and Fence{current+1} to everyone when the request completes. A Token or Heartbeat
// for a ReqID the router no longer knows is answered with Fence{math.MaxUint64}.
type Fence struct {
	ReqID string
	Epoch uint64
}

// Checkpointed reports that every block covering the first NTokens tokens of the
// context (prompt included) is confirmed by r distinct cache nodes. NTokens is a
// multiple of the block size B.
type Checkpointed struct {
	ReqID   string
	Epoch   uint64
	NTokens int32
}

// ---- worker <-> cache node ----

// Put stores an immutable block. It is idempotent, and the first writer wins.
type Put struct {
	RPCID uint64
	Name  string
	Blob  []byte
}

// PutResp answers the Put with the same RPCID. OK means the node stores the block.
type PutResp struct {
	RPCID uint64
	OK    bool
}

// Get asks a cache node for the block stored under Name.
type Get struct {
	RPCID uint64
	Name  string
}

// GetResp answers the Get with the same RPCID. Found is false if the node does not
// store the name (never stored, evicted, or lost in a crash).
type GetResp struct {
	RPCID uint64
	Found bool
	Blob  []byte
}

// Type implements Message.
func (*Generate) Type() MsgType { return TGenerate }

// Type implements Message.
func (*Deliver) Type() MsgType { return TDeliver }

// Type implements Message.
func (*ClientAck) Type() MsgType { return TClientAck }

// Type implements Message.
func (*Reject) Type() MsgType { return TReject }

// Type implements Message.
func (*Heartbeat) Type() MsgType { return THeartbeat }

// Type implements Message.
func (*Assign) Type() MsgType { return TAssign }

// Type implements Message.
func (*Token) Type() MsgType { return TToken }

// Type implements Message.
func (*Ack) Type() MsgType { return TAck }

// Type implements Message.
func (*Fence) Type() MsgType { return TFence }

// Type implements Message.
func (*Checkpointed) Type() MsgType { return TCheckpointed }

// Type implements Message.
func (*Put) Type() MsgType { return TPut }

// Type implements Message.
func (*PutResp) Type() MsgType { return TPutResp }

// Type implements Message.
func (*Get) Type() MsgType { return TGet }

// Type implements Message.
func (*GetResp) Type() MsgType { return TGetResp }

// Type implements Message.
func (*Cancel) Type() MsgType { return TCancel }
