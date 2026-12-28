// Copyright 2026 NVIDIA CORPORATION
// SPDX-License-Identifier: Apache-2.0

package resources

import (
	"context"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strings"
	"sync"

	v1 "k8s.io/api/core/v1"
	resourceapi "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	commonmath "github.com/kai-scheduler/api/utilities/math"
)

const (
	// NanoGPUsPerGPU is the number of nano-GPUs in one GPU. Shares of a GPU are counted in integer
	// nano-GPUs so that adding and removing them is exact.
	NanoGPUsPerGPU = int64(1_000_000_000)

	// gpuShareCapacityName is the device capacity that decides how much of a GPU a share is worth.
	gpuShareCapacityName = "memory"
)

// DRAGPUs is the amount of GPU that DRA claims take: whole devices, and shares of devices that
// several claims can use at once (consumable capacity, KEP-5075).
type DRAGPUs struct {
	// Devices is the number of whole GPU devices.
	Devices int64
	// NanoShares is the sum of the shares, in nano-GPUs.
	NanoShares int64
}

// GPUs returns the devices and shares as a number of GPUs.
func (g DRAGPUs) GPUs() float64 {
	return float64(g.Devices) + g.Shares()
}

// Shares returns the shares as a number of GPUs.
func (g DRAGPUs) Shares() float64 {
	return float64(g.NanoShares) / float64(NanoGPUsPerGPU)
}

// Add returns the sum of g and other, saturating instead of overflowing.
func (g DRAGPUs) Add(other DRAGPUs) DRAGPUs {
	return DRAGPUs{
		Devices:    commonmath.SaturatingAdd(g.Devices, other.Devices),
		NanoShares: commonmath.SaturatingAdd(g.NanoShares, other.NanoShares),
	}
}

// Quantity returns the devices and shares as a quantity of GPUs.
func (g DRAGPUs) Quantity() resource.Quantity {
	quantity := *resource.NewQuantity(g.Devices, resource.DecimalSI)
	if g.NanoShares != 0 {
		quantity.Add(*resource.NewScaledQuantity(g.NanoShares, resource.Nano))
	}
	return quantity
}

type gpuDeviceKey struct {
	driver, pool, device string
}

type gpuDevice struct {
	generation int64
	capacity   map[resourceapi.QualifiedName]resourceapi.DeviceCapacity
}

type shareableGPU struct {
	driver   string
	capacity map[resourceapi.QualifiedName]resourceapi.DeviceCapacity
}

// GPUDeviceCapacities holds the capacities of the GPU devices published in ResourceSlices. They are
// needed to tell how much of a GPU a claim's share is. A nil value knows no devices.
type GPUDeviceCapacities struct {
	devices map[gpuDeviceKey]gpuDevice

	// inScope are the shareable devices of the scheduler's nodes. Shares whose device is not known are
	// estimated from them.
	inScope       []shareableGPU
	sharesEnabled bool

	estimatesLock sync.Mutex
	estimates     map[string]int64
}

// NewGPUDeviceCapacities indexes the GPU devices of the slices.
//
// hasNode and sharesEnabled describe the scheduler that places the pods. Every component that counts
// the GPUs of a claim has to pass the same, or their estimates for unallocated claims differ:
//   - hasNode reports whether the scheduler uses the node. A nil hasNode accepts every node.
//   - sharesEnabled is whether its DRA allocator can allocate shares (the DRAConsumableCapacity
//     feature). Without it the allocator ignores the capacity a claim requests.
func NewGPUDeviceCapacities(
	resourceSlices []*resourceapi.ResourceSlice, hasNode func(nodeName string) bool, sharesEnabled bool,
) *GPUDeviceCapacities {
	capacities := &GPUDeviceCapacities{
		devices:       map[gpuDeviceKey]gpuDevice{},
		sharesEnabled: sharesEnabled,
		estimates:     map[string]int64{},
	}
	for _, slice := range resourceSlices {
		if !IsGPUDeviceClass(slice.Spec.Driver) {
			continue
		}
		// Devices that are not local to one node can be used from any node.
		inScope := hasNode == nil || slice.Spec.NodeName == nil || hasNode(*slice.Spec.NodeName)
		for i := range slice.Spec.Devices {
			device := &slice.Spec.Devices[i]
			// Only these devices can be allocated as shares, so no others are ever looked up.
			if !ptr.Deref(device.AllowMultipleAllocations, false) {
				continue
			}
			key := gpuDeviceKey{driver: slice.Spec.Driver, pool: slice.Spec.Pool.Name, device: device.Name}
			// While a driver updates its pool, slices of the previous generation can still exist.
			if known, found := capacities.devices[key]; !found || slice.Spec.Pool.Generation > known.generation {
				capacities.devices[key] = gpuDevice{generation: slice.Spec.Pool.Generation, capacity: device.Capacity}
			}
			if inScope {
				capacities.inScope = append(capacities.inScope, shareableGPU{driver: slice.Spec.Driver, capacity: device.Capacity})
			}
		}
	}
	return capacities
}

// AllocatedShare returns how much of its GPU an allocation result takes, in nano-GPUs. isShare is
// false when the result holds a whole device. A share counts as a whole GPU if its size cannot be told,
// because its device has no memory capacity, or is not published and cannot be estimated.
func (c *GPUDeviceCapacities) AllocatedShare(result *resourceapi.DeviceRequestAllocationResult) (nanoGPUs int64, isShare bool) {
	if result.ShareID == nil {
		return 0, false
	}
	if c == nil {
		return NanoGPUsPerGPU, true
	}
	device, found := c.devices[gpuDeviceKeyOf(result)]
	if !found {
		return c.estimateUnpublishedShare(result), true
	}
	if share, fits := consumedShare(result.ConsumedCapacity, device.capacity); fits {
		return share, true
	}
	return NanoGPUsPerGPU, true
}

// UnpublishedDevices returns the GPU devices, as driver/pool/device, that the claims hold shares of but
// no ResourceSlice publishes, for example while their driver restarts. These shares are estimated.
func (c *GPUDeviceCapacities) UnpublishedDevices(claims []*resourceapi.ResourceClaim) []string {
	if c == nil {
		return nil
	}
	var unpublished []string
	for _, claim := range claims {
		if claim.Status.Allocation == nil {
			continue
		}
		for i := range claim.Status.Allocation.Devices.Results {
			result := &claim.Status.Allocation.Devices.Results[i]
			if result.ShareID == nil || !IsGPUDeviceClass(result.Driver) {
				continue
			}
			if _, found := c.devices[gpuDeviceKeyOf(result)]; !found {
				unpublished = append(unpublished, result.Driver+"/"+result.Pool+"/"+result.Device)
			}
		}
	}
	slices.Sort(unpublished)
	return slices.Compact(unpublished)
}

func gpuDeviceKeyOf(result *resourceapi.DeviceRequestAllocationResult) gpuDeviceKey {
	return gpuDeviceKey{driver: result.Driver, pool: result.Pool, device: result.Device}
}

// estimateUnpublishedShare returns the size of an allocated share whose device is not published, taken
// from the driver's other devices. Counting it as a whole GPU would raise what its queue is charged for
// pods that are already running, and could get other pods of the queue reclaimed.
func (c *GPUDeviceCapacities) estimateUnpublishedShare(result *resourceapi.DeviceRequestAllocationResult) int64 {
	share, found := c.smallestShare(result.Driver, result.ConsumedCapacity,
		func(device shareableGPU) (int64, bool) {
			if device.driver != result.Driver {
				return 0, false
			}
			return consumedShare(result.ConsumedCapacity, device.capacity)
		})
	if !found {
		return NanoGPUsPerGPU
	}
	return share
}

// estimateShare returns how much of a GPU each device of an unallocated request will take, in
// nano-GPUs. The exact share depends on the device the request is allocated. found is false if no known
// device can hold the request.
func (c *GPUDeviceCapacities) estimateShare(request *resourceapi.CapacityRequirements) (nanoGPUs int64, found bool) {
	if c == nil || !c.sharesEnabled || request == nil || len(request.Requests) == 0 {
		return 0, false
	}
	return c.smallestShare("", request.Requests, func(device shareableGPU) (int64, bool) {
		return requestedShare(request, device.capacity)
	})
}

// smallestShare returns the smallest share that shareOf gives for the devices in scope, which is that
// of the largest device. Results are cached by driver and amounts.
//
// A queue without room for the smallest share has no room for the claim on any device, while a larger
// estimate would reject claims that fit.
func (c *GPUDeviceCapacities) smallestShare(
	driver string, amounts map[resourceapi.QualifiedName]resource.Quantity,
	shareOf func(shareableGPU) (nanoGPUs int64, fits bool),
) (nanoGPUs int64, found bool) {
	if len(c.inScope) == 0 {
		return 0, false
	}

	key := estimateKey(driver, amounts)
	c.estimatesLock.Lock()
	defer c.estimatesLock.Unlock()
	if estimate, cached := c.estimates[key]; cached {
		return estimate, estimate >= 0
	}

	estimate := int64(-1)
	for _, device := range c.inScope {
		share, fits := shareOf(device)
		if fits && (estimate < 0 || share < estimate) {
			estimate = share
		}
	}
	c.estimates[key] = estimate
	return estimate, estimate >= 0
}

func estimateKey(driver string, amounts map[resourceapi.QualifiedName]resource.Quantity) string {
	parts := make([]string, 0, len(amounts))
	for name, quantity := range amounts {
		parts = append(parts, string(name)+"="+quantity.String())
	}
	slices.Sort(parts)
	return driver + ":" + strings.Join(parts, ",")
}

// consumedShare returns the share of a device with the given capacity that an allocation consumes. fits
// is false if the device has no memory capacity, or less than what is consumed.
func consumedShare(
	amounts map[resourceapi.QualifiedName]resource.Quantity,
	deviceCapacity map[resourceapi.QualifiedName]resourceapi.DeviceCapacity,
) (nanoGPUs int64, fits bool) {
	name, capacity, found := shareCapacity(deviceCapacity)
	if !found {
		return 0, false
	}
	consumed, found := amounts[name]
	if !found || consumed.Cmp(capacity.Value) > 0 {
		return 0, false
	}
	return nanoRatio(consumed, capacity.Value), true
}

// requestedShare returns the share of a device with the given capacity that the request would be
// allocated. fits is false if the device cannot hold the request even when it is unused.
func requestedShare(
	request *resourceapi.CapacityRequirements, deviceCapacity map[resourceapi.QualifiedName]resourceapi.DeviceCapacity,
) (nanoGPUs int64, fits bool) {
	for name, requested := range request.Requests {
		capacity, found := deviceCapacity[name]
		if !found {
			return 0, false
		}
		consumed, valid := consumedCapacity(&requested, capacity)
		if !valid || consumed.Cmp(capacity.Value) > 0 {
			return 0, false
		}
	}

	name, capacity, found := shareCapacity(deviceCapacity)
	if !found {
		return NanoGPUsPerGPU, true
	}
	var requested *resource.Quantity
	if quantity, isRequested := request.Requests[name]; isRequested {
		requested = &quantity
	}
	consumed, _ := consumedCapacity(requested, capacity)
	return nanoRatio(consumed, capacity.Value), true
}

// consumedCapacity returns what the DRA allocator would record as consumed for a request. It follows
// calculateConsumedCapacity and violatesPolicy in k8s.io/dynamic-resource-allocation, which are not
// exported. valid is false if the request policy does not allow the request.
func consumedCapacity(requested *resource.Quantity, capacity resourceapi.DeviceCapacity) (consumed resource.Quantity, valid bool) {
	policy := capacity.RequestPolicy
	if requested == nil {
		if policy != nil && policy.Default != nil {
			return *policy.Default, true
		}
		return capacity.Value, true
	}
	if policy == nil {
		return *requested, true
	}

	switch {
	case policy.ValidRange != nil && policy.ValidRange.Min != nil:
		consumed = roundUpToRange(*requested, policy.ValidRange)
		return consumed, policy.ValidRange.Max == nil || consumed.Cmp(*policy.ValidRange.Max) <= 0
	case len(policy.ValidValues) > 0:
		// The API server requires the valid values to be sorted.
		for _, value := range policy.ValidValues {
			if requested.Cmp(value) <= 0 {
				return value, true
			}
		}
		return *requested, false
	}
	return *requested, true
}

func roundUpToRange(requested resource.Quantity, validRange *resourceapi.CapacityRequestPolicyRange) resource.Quantity {
	if requested.Cmp(*validRange.Min) <= 0 {
		return *validRange.Min
	}
	if validRange.Step == nil || validRange.Step.Value() <= 0 {
		return requested
	}
	minimum, step := validRange.Min.Value(), validRange.Step.Value()
	steps := (requested.Value() - minimum) / step
	if (requested.Value()-minimum)%step != 0 {
		steps++
	}
	return *resource.NewQuantity(minimum+steps*step, resource.BinarySI)
}

// shareCapacity finds the capacity that decides the size of a share. Drivers can publish it with or
// without their domain, as "memory" or "gpu.example.com/memory".
func shareCapacity(
	deviceCapacity map[resourceapi.QualifiedName]resourceapi.DeviceCapacity,
) (resourceapi.QualifiedName, resourceapi.DeviceCapacity, bool) {
	if capacity, found := deviceCapacity[gpuShareCapacityName]; found {
		return gpuShareCapacityName, capacity, true
	}
	// Two domains could publish a memory capacity: pick the first by name, so every caller agrees.
	var match resourceapi.QualifiedName
	for name := range deviceCapacity {
		if strings.HasSuffix(string(name), "/"+gpuShareCapacityName) && (match == "" || name < match) {
			match = name
		}
	}
	if match == "" {
		return "", resourceapi.DeviceCapacity{}, false
	}
	return match, deviceCapacity[match], true
}

// nanoRatio returns consumed/total in nano-GPUs, between 0 and one GPU. It rounds down, so that
// shares which fill a device never add up to more than one GPU.
func nanoRatio(consumed, total resource.Quantity) int64 {
	if total.Sign() <= 0 || consumed.Cmp(total) >= 0 {
		return NanoGPUsPerGPU
	}
	if consumed.Sign() <= 0 {
		return 0
	}
	consumedValue, totalValue := consumed.Value(), total.Value()
	if totalValue <= math.MaxInt64/1000 {
		// Value rounds up to whole units, which matters for small totals.
		consumedValue, totalValue = consumed.MilliValue(), total.MilliValue()
	}
	if consumedValue >= totalValue {
		return NanoGPUsPerGPU
	}
	high, low := bits.Mul64(uint64(consumedValue), uint64(NanoGPUsPerGPU))
	ratio, _ := bits.Div64(high, low, uint64(totalValue))
	return int64(ratio)
}

// ExtractDRAGPUsFromClaims returns the GPUs that the claims take, by device class. It counts like
// ExtractDRAGPUResourcesFromClaims, except that a claim for part of a GPU's capacity counts as the
// share of the GPU it was allocated, or is estimated to take while it is unallocated.
func ExtractDRAGPUsFromClaims(
	podResourceClaims []*resourceapi.ResourceClaim, capacities *GPUDeviceCapacities,
) map[string]DRAGPUs {
	gpusByDeviceClass := map[string]DRAGPUs{}
	for _, claim := range podResourceClaims {
		// Skip synthetic extended-resource claims; their GPU count is already in pod.Spec.
		if claim.Annotations[resourceapi.ExtendedResourceClaimAnnotation] == "true" {
			continue
		}
		gpus := DRAGPUs{}
		for i := range claim.Spec.Devices.Requests {
			gpus = gpus.Add(countRequestGPUs(claim, &claim.Spec.Devices.Requests[i], capacities))
		}
		if deviceClassName := getGPUDeviceClassNameFromClaim(claim); deviceClassName != "" && gpus != (DRAGPUs{}) {
			gpusByDeviceClass[deviceClassName] = gpusByDeviceClass[deviceClassName].Add(gpus)
		}
	}
	return gpusByDeviceClass
}

func countRequestGPUs(
	claim *resourceapi.ResourceClaim, request *resourceapi.DeviceRequest, capacities *GPUDeviceCapacities,
) DRAGPUs {
	if !isGPUConsumingRequest(*request) {
		return DRAGPUs{}
	}
	devices := countGPUDevicesFromRequest(claim, request)
	if claim.Status.Allocation != nil {
		if allocated, hasShares := countAllocatedGPUs(claim.Status.Allocation, request.Name, capacities); hasShares {
			return allocated
		}
		return DRAGPUs{Devices: devices}
	}
	if share, found := capacities.estimateShare(request.Exactly.Capacity); found {
		return DRAGPUs{NanoShares: saturatingMultiply(devices, share)}
	}
	return DRAGPUs{Devices: devices}
}

func countAllocatedGPUs(
	allocation *resourceapi.AllocationResult, requestName string, capacities *GPUDeviceCapacities,
) (gpus DRAGPUs, hasShares bool) {
	for i := range allocation.Devices.Results {
		result := &allocation.Devices.Results[i]
		if result.Request != requestName {
			continue
		}
		if share, isShare := capacities.AllocatedShare(result); isShare {
			hasShares = true
			gpus = gpus.Add(DRAGPUs{NanoShares: share})
		} else {
			gpus = gpus.Add(DRAGPUs{Devices: 1})
		}
	}
	return gpus, hasShares
}

func saturatingMultiply(count, value int64) int64 {
	if count > 0 && value > math.MaxInt64/count {
		return math.MaxInt64
	}
	return count * value
}

// NeedsGPUDeviceCapacities reports whether any of the claims requests or holds a share of a GPU, so
// that counting its GPUs needs the device capacities.
func NeedsGPUDeviceCapacities(claims []*resourceapi.ResourceClaim) bool {
	for _, claim := range claims {
		for _, request := range claim.Spec.Devices.Requests {
			if isGPUConsumingRequest(request) && request.Exactly.Capacity != nil && len(request.Exactly.Capacity.Requests) > 0 {
				return true
			}
		}
		if claim.Status.Allocation == nil || !IsGpuResourceClaim(claim) {
			continue
		}
		for _, result := range claim.Status.Allocation.Devices.Results {
			if result.ShareID != nil {
				return true
			}
		}
	}
	return false
}

// FetchGPUDeviceCapacities returns the device capacities needed to count the claims' GPUs, or nil if
// they are not needed. nodeSelector selects the nodes of the scheduler that places the pods; for
// sharesEnabled see NewGPUDeviceCapacities. Shares only exist in clusters that serve the v1 API.
func FetchGPUDeviceCapacities(
	ctx context.Context, claims []*resourceapi.ResourceClaim, kubeClient client.Client, draAPIVersion string,
	nodeSelector labels.Selector, sharesEnabled bool,
) (*GPUDeviceCapacities, error) {
	if draAPIVersion != "V1" || !NeedsGPUDeviceCapacities(claims) {
		return nil, nil
	}
	// The objects are only read, so a cached client does not need to copy them.
	sliceList := &resourceapi.ResourceSliceList{}
	if err := kubeClient.List(ctx, sliceList, client.UnsafeDisableDeepCopy); err != nil {
		return nil, fmt.Errorf("failed to list resource slices: %w", err)
	}
	nodeList := &v1.NodeList{}
	if err := kubeClient.List(ctx, nodeList, client.UnsafeDisableDeepCopy,
		client.MatchingLabelsSelector{Selector: nodeSelector}); err != nil {
		return nil, fmt.Errorf("failed to list nodes: %w", err)
	}

	resourceSlices := make([]*resourceapi.ResourceSlice, 0, len(sliceList.Items))
	for i := range sliceList.Items {
		resourceSlices = append(resourceSlices, &sliceList.Items[i])
	}
	nodeNames := make(map[string]bool, len(nodeList.Items))
	for i := range nodeList.Items {
		nodeNames[nodeList.Items[i].Name] = true
	}
	hasNode := func(nodeName string) bool { return nodeNames[nodeName] }
	return NewGPUDeviceCapacities(resourceSlices, hasNode, sharesEnabled), nil
}

// DRAGPUResourceList returns the GPUs that the claims take as a resource list keyed by device class.
func DRAGPUResourceList(claims []*resourceapi.ResourceClaim, capacities *GPUDeviceCapacities) v1.ResourceList {
	gpuResources := v1.ResourceList{}
	for deviceClassName, gpus := range ExtractDRAGPUsFromClaims(claims, capacities) {
		gpuResources[v1.ResourceName(deviceClassName)] = gpus.Quantity()
	}
	return gpuResources
}
